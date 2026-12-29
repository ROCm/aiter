# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Two-kernel skinny (GEMV) Gated Residual for small-M decode.

Kernel A (:func:`_build_down_fused`) is combine + per-stream RMS + down/inject
GEMV + split-K reduce + SiLU. One wave owns one merged-weight column ``n`` of one
stream ``s`` and covers the whole stream with 16-byte loads, so it re-forms its
slice of ``r2`` and the stream's sum of squares itself: the RMS needs no
prologue kernel and ``xn`` is never materialized. The ``hc`` waves of a column
then meet through a counter; the last to arrive sums their partials and writes
``packed`` (lora after SiLU, inject columns raw). That replaces the prologue and
the reduce launches.

Kernel B (:func:`_build_up_mix_grouped`) is the up GEMV + gated mean. A wave
owns one output channel and splits its lanes into ``hc`` groups, one stream per
group, so the ``hc`` low-rank dots reduce together in ``log2(WAVE / hc)`` steps
instead of one full-wave reduction per stream.

Stores that only one wave or lane may perform go through a buffer view bounded
to the tensor, with the other offsets pushed past the end so the hardware drops
them. The partial stores and the arrival atomic take global addresses, so they
run under a lane-0 branch.
"""

import math
import os
from collections import OrderedDict
from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import ReductionOp, T

from aiter.ops.flydsl.kernels.act import sigmoid_f32
from aiter.ops.flydsl.kernels.communication_ops_utils import (
    atomic_add_agent_acq_rel,
    atomic_add_agent_acq_rel_av_none,
    av_store_b128,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    GTensor,
    _run_compiled,
    buf_copy_load,
    buf_copy_store,
    ptr_buf_tensor,
)

from .common import arch_name, is_skinny_only_arch, wave_size

WAVE = 64  # the grouped up kernel is wave64; RDNA4 runs _build_up_mix_rows
# CDNA: sc1, agent-visible partial loads (partials are read across XCDs, which
# do not share L2). RDNA4: the same bit is SCOPE_DEV.
CPOL_AGENT = 0x10
DOWN_VEC = 8  # bf16 per 16-byte load
HALF = DOWN_VEC // 2  # fp32 accumulator width in the down GEMV
UP_VEC = 4
# Most channels per block of the RDNA4 up kernel. A block's output store is
# chan_per_block bf16 wide; at 16 B or more the kernel runs at the weight-read
# time, narrower stores were measured 1.5-2.5x slower on gfx1201.
UP_CHAN_RDNA = 16
PART_M = 4  # partial slots per column; bounds m_rows
# i32 per arrival slot: one 128-byte line each, so columns' atomics don't
# serialize on a shared line.
COUNTER_STRIDE = 32


def _bounded(t, elem, n_elems, unit_elems=1):
    return ptr_buf_tensor(
        t,
        elem,
        unit_elems=unit_elems,
        unit_stride=1,
        num_records_bytes=n_elems * (elem.width // 8),
    )


@lru_cache(maxsize=64)
def _build_down_fused(
    hidden: int,
    n_pad: int,
    hc_count: int,
    lowrank: int,
    m_rows: int,
    eps: float,
    inj_stride: int,
    waves_per_block: int,
    cols_per_wave: int,
    m_groups: int = 1,
    combine: bool = True,
    fold_w: bool = True,
    w_len: int = 0,
    w_bf16: bool = True,
    rdna: bool = False,
):
    # combine=False normalizes the residual as-is: block_output/injection are
    # unread and r2 is not written (the up kernel then reads the residual).
    # fold_w=False applies the norm's (1 + w) to the weight in fp32 instead of
    # expecting it baked into w_dn; w_len selects a shared or per-branch w.
    # rdna selects wave32 and the plain acq_rel publication (no AV accesses).
    wave = 32 if rdna else 64
    stream_dim = hidden // hc_count
    cols_per_block = waves_per_block * cols_per_wave
    per_iter = wave * DOWN_VEC
    assert stream_dim % per_iter == 0, f"stream_dim={stream_dim} % {per_iter}"
    assert n_pad % cols_per_block == 0
    # A 16-byte coherent store carries PART_M f32 dots; more rows spill into
    # consecutive chunks. Repeated r2 reads grow with the chunk count, so this
    # schedule is restricted to small M.
    n_chunks = (m_rows + PART_M - 1) // PART_M
    # The arrival counters are never reset; they only have to wrap cleanly.
    assert hc_count & (hc_count - 1) == 0, "hc_count must be a power of two"
    iters = stream_dim // per_iter
    block_threads = waves_per_block * wave
    log2_wave = int(math.log2(wave))
    inv_hc = 1.0 / hc_count
    inv_hs = 1.0 / stream_dim
    total_rows = m_groups * m_rows
    r2_elems = total_rows * hidden
    rrms_elems = total_rows * hc_count
    part_group_elems = hc_count * n_pad * PART_M * n_chunks
    part_elems = m_groups * part_group_elems
    packed_elems = total_rows * n_pad
    shared_w = w_len != hidden

    @flyc.kernel(
        name=f"gr_skinny_down_hc{hc_count}_h{hidden}_np{n_pad}_m{m_rows}"
        f"_g{m_groups}_is{inj_stride}_w{waves_per_block}_c{cols_per_wave}"
        f"{'' if combine else '_nocomb'}"
        f"{'' if fold_w else f'_nw{w_len}' + ('bf16' if w_bf16 else 'f32')}"
        f"{'_rdna' if rdna else ''}",
        known_block_size=[block_threads, 1, 1],
    )
    def kernel(
        residual: fx.Tensor,  # [m_rows, hidden] bf16
        block_output: fx.Tensor,  # [m_rows, stream_dim] bf16
        injection: fx.Tensor,  # [m_rows, hc] bf16, row stride inj_stride
        w_dn: fx.Tensor,  # [n_pad, hidden] bf16, (1+w) folded in if fold_w
        norm_w: fx.Tensor,  # [w_len] bf16 or f32, read only if not fold_w
        r2_out: fx.Tensor,  # [m_rows, hidden] bf16
        rrms_out: fx.Tensor,  # [m_rows, hc] f32
        partial: fx.Tensor,  # [hc, n_pad, PART_M] f32
        packed: fx.Tensor,  # [m_rows, n_pad] bf16
        counters: fx.Tensor,  # [m_groups * n_pad * COUNTER_STRIDE] i32, persistent
    ):
        tid = fx.thread_idx.x
        wid = tid // wave
        lane = tid % wave
        grp = fx.block_idx.x * waves_per_block + wid
        n0 = grp * cols_per_wave
        mg = fx.block_idx.y
        m_base = mg * m_rows
        s = fx.block_idx.z

        res_g = GTensor(residual, T.bf16, (1, r2_elems))
        y_g = GTensor(block_output, T.bf16, (1, total_rows * stream_dim))
        inj_g = GTensor(injection, T.bf16, (1, total_rows * inj_stride))
        w_g = GTensor(w_dn, T.bf16, (1, n_pad * hidden))
        r2_t = _bounded(r2_out, fx.BFloat16, r2_elems, DOWN_VEC)
        rrms_t = _bounded(rrms_out, fx.Float32, rrms_elems)
        part_t = _bounded(partial, fx.Float32, part_elems, PART_M)
        part_base = fx.Int64(fx.ptrtoint(fx.get_iter(partial)))

        def part_addr(elem_off):
            return part_base + fx.Int64(elem_off) * fx.Int64(4)

        packed_t = _bounded(packed, fx.BFloat16, packed_elems)

        # Column 0 of each stream writes that stream's r2 and rrms.
        is_n0 = n0 == fx.Int32(0)

        # One r2 re-form feeds cols_per_wave weight rows. The dots and the sum
        # of squares accumulate lane-wise in HALF-wide fp32 vectors, two FMAs
        # per 16-byte load, which lower to packed FMAs; each reduces to a
        # scalar once, after the loop.
        acc = [[None] * m_rows for _ in range_constexpr(cols_per_wave)]
        sq = [None] * m_rows
        # Occupancy here is bounded by the grid (~1 wave per SIMD), not by
        # registers, so latency is only hidden if every load is in flight before
        # the first use. The scheduler won't batch them on its own, and would
        # hoist the gate and r2 math above them; the sched_barrier below keeps
        # every load ahead of the first wait. Not for multi-row kernels on
        # gfx942: there it holds them at 256 VGPRs, and M=4 runs ~12% slower.
        inj_raw = [
            inj_g.load((m_base + m) * inj_stride + s, vec_size=1)
            for m in range_constexpr(m_rows if combine else 0)
        ]
        ks = [i * per_iter + lane * DOWN_VEC for i in range_constexpr(iters)]
        w_raw = [
            [
                w_g.load((n0 + cc) * hidden + s * stream_dim + ks[i], vec_size=DOWN_VEC)
                for cc in range_constexpr(cols_per_wave)
            ]
            for i in range_constexpr(iters)
        ]
        r_raw = [
            [
                res_g.load(
                    (m_base + m) * hidden + s * stream_dim + ks[i],
                    vec_size=DOWN_VEC,
                )
                for m in range_constexpr(m_rows)
            ]
            for i in range_constexpr(iters)
        ]
        y_raw = [
            [
                y_g.load((m_base + m) * stream_dim + ks[i], vec_size=DOWN_VEC)
                for m in range_constexpr(m_rows)
            ]
            for i in range_constexpr(iters if combine else 0)
        ]
        # The RMS sums the raw r2, so (1 + w) goes on one GEMV operand:
        # x + x * w, or w_dn + w_dn * w when that has fewer vectors per
        # iteration. Only gfx942 takes the latter; on gfx950 the per-iteration
        # norm-weight load it needs costs more than the FMAs it saves.
        gfx942 = arch_name() == "gfx942"
        affine_w = not fold_w and m_rows >= cols_per_wave and gfx942
        affine_x = not fold_w and not affine_w
        nw_raw = []
        if const_expr(not fold_w):
            nw_g = GTensor(norm_w, T.bf16 if w_bf16 else T.f32, (1, w_len))
            nw_vec = DOWN_VEC if w_bf16 else DOWN_VEC // 2

            def load_nw(i):
                base = ks[i] if shared_w else s * stream_dim + ks[i]
                return [
                    nw_g.load(base + h * nw_vec, vec_size=nw_vec)
                    for h in range_constexpr(DOWN_VEC // nw_vec)
                ]

            # With the affine on w_dn the norm weight is loaded per iteration
            # instead: in flight with the rest, it takes the multi-row kernel
            # past 256 VGPRs on gfx942, and grids with more waves than SIMDs
            # then need a second round.
            if const_expr(affine_x):
                nw_raw = [load_nw(i) for i in range_constexpr(iters)]
        if const_expr(not gfx942 or m_rows == 1):
            rocdl.sched_barrier(0)

        gate = [
            fx.Float32(2.0)
            * sigmoid_f32(fx.BFloat16(iv).to(fx.Float32) * fx.Float32(inv_hc))
            for iv in inj_raw
        ]

        for i in range_constexpr(iters):
            k = ks[i]
            wv = [
                fx.Vector(w_raw[i][cc]).to(fx.Float32)
                for cc in range_constexpr(cols_per_wave)
            ]
            if const_expr(not fold_w):
                nwv = fx.Vector.from_elements(
                    [
                        fx.Vector(part).to(fx.Float32)[e]
                        for part in (nw_raw[i] if const_expr(affine_x) else load_nw(i))
                        for e in range_constexpr(nw_vec)
                    ],
                    dtype=fx.Float32,
                )
                if const_expr(affine_w):
                    wv = [fmath.fma(w, nwv, w) for w in wv]
            for m in range_constexpr(m_rows):
                gm = m_base + m
                off = gm * hidden + s * stream_dim + k
                if const_expr(combine):
                    rv = fx.Vector(r_raw[i][m]).to(fx.Float32)
                    yv = fx.Vector(y_raw[i][m]).to(fx.Float32)
                    comb = [rv[e] + yv[e] * gate[m] for e in range_constexpr(DOWN_VEC)]
                    cb = fx.Vector.from_elements(comb, dtype=fx.Float32).to(fx.BFloat16)
                    buf_copy_store(
                        r2_t,
                        is_n0.select(off, fx.Int32(r2_elems)),
                        cb,
                        elem=fx.BFloat16,
                        unit_elems=DOWN_VEC,
                    )
                else:
                    cb = fx.Vector(r_raw[i][m])
                cf = cb.to(fx.Float32)
                xv = fmath.fma(cf, nwv, cf) if const_expr(affine_x) else cf
                for h in range_constexpr(2):
                    a, b = h * HALF, (h + 1) * HALF
                    cfh, xvh = cf[a:b], xv[a:b]
                    first = const_expr(i == 0 and h == 0)
                    sq[m] = cfh * cfh if first else fmath.fma(cfh, cfh, sq[m])
                    for cc in range_constexpr(cols_per_wave):
                        wh = wv[cc][a:b]
                        acc[cc][m] = (
                            xvh * wh if first else fmath.fma(xvh, wh, acc[cc][m])
                        )

        for m in range_constexpr(m_rows):
            sq[m] = sq[m].reduce(ReductionOp.ADD, fx.Float32(0.0))
            for cc in range_constexpr(cols_per_wave):
                acc[cc][m] = acc[cc][m].reduce(ReductionOp.ADD, fx.Float32(0.0))

        for sh in range_constexpr(log2_wave):
            off = wave // (2 << sh)
            for m in range_constexpr(m_rows):
                sq[m] = sq[m] + fx.gpu.shuffle_xor(sq[m], off, wave)
                for cc in range_constexpr(cols_per_wave):
                    acc[cc][m] = acc[cc][m] + fx.gpu.shuffle_xor(acc[cc][m], off, wave)

        # After the butterfly every lane holds the same rstd and dots, so lane 0
        # alone stores them and arrives.
        is_lane0 = lane == fx.Int32(0)
        rstds = []
        for m in range_constexpr(m_rows):
            gm = m_base + m
            rstd = fmath.rsqrt(sq[m] * fx.Float32(inv_hs) + fx.Float32(eps))
            buf_copy_store(
                rrms_t,
                (is_n0 & is_lane0).select(gm * hc_count + s, fx.Int32(rrms_elems)),
                rstd,
                elem=fx.Float32,
            )
            rstds.append(rstd)

        # Partials are written with agent-scope AV stores, and the acq_rel
        # arrival RMW is tagged amdgcn-av:none, so it orders them without L2
        # maintenance. The partial loads below are raw sc1 buffer loads rather
        # than AV loads: visibility on that side relies on the gfx942/gfx950
        # cache policy, not on the LLVM memory model. Only lane 0 arrives and
        # only lane 0 of the last wave writes, so the lane that acquires is the
        # lane whose loads reach ``packed``.
        slot = fx.Int64(fx.ptrtoint(fx.get_iter(counters))) + fx.Int64(
            (mg * n_pad + grp) * COUNTER_STRIDE
        ) * fx.Int64(4)
        # RDNA4: the arrival's acquire orders plain loads after it.
        part_cm = 0 if rdna else CPOL_AGENT
        arrival = fx.Int32(0)
        if is_lane0:
            for cc in range_constexpr(cols_per_wave):
                alldots = [acc[cc][m] * rstds[m] for m in range_constexpr(m_rows)]
                for ch in range_constexpr(n_chunks):
                    dots = [
                        alldots[ch * PART_M + mm]
                        for mm in range_constexpr(min(PART_M, m_rows - ch * PART_M))
                    ]
                    for _ in range_constexpr(PART_M - len(dots)):
                        dots.append(fx.Float32(0.0))
                    part_off = (
                        mg * part_group_elems
                        + ((s * n_pad + n0 + cc) * n_chunks + ch) * PART_M
                    )
                    dvec = fx.Vector.from_elements(dots, dtype=fx.Float32)
                    if const_expr(rdna):
                        # SCOPE_DEV store, ordered by the acq_rel arrival below.
                        buf_copy_store(
                            part_t,
                            part_off,
                            dvec,
                            elem=fx.Float32,
                            unit_elems=PART_M,
                            cache_modifier=CPOL_AGENT,
                        )
                    else:
                        av_store_b128(part_addr(part_off), dvec)
            if const_expr(rdna):
                arrival = fx.Int32(atomic_add_agent_acq_rel(slot, fx.Int32(1)))
            else:
                arrival = fx.Int32(atomic_add_agent_acq_rel_av_none(slot, fx.Int32(1)))
        is_last = (arrival & fx.Int32(hc_count - 1)) == fx.Int32(hc_count - 1)
        writer = is_last & is_lane0

        for cc in range_constexpr(cols_per_wave):
            n = n0 + cc
            is_lora = n < fx.Int32(lowrank)
            for ch in range_constexpr(n_chunks):
                tot = fx.Vector(
                    buf_copy_load(
                        part_t,
                        mg * part_group_elems + (n * n_chunks + ch) * PART_M,
                        elem=fx.Float32,
                        unit_elems=PART_M,
                        cache_modifier=part_cm,
                    )
                )
                for ss in range_constexpr(1, hc_count):
                    tot = tot + fx.Vector(
                        buf_copy_load(
                            part_t,
                            mg * part_group_elems
                            + ((ss * n_pad + n) * n_chunks + ch) * PART_M,
                            elem=fx.Float32,
                            unit_elems=PART_M,
                            cache_modifier=part_cm,
                        )
                    )
                for mm in range_constexpr(min(PART_M, m_rows - ch * PART_M)):
                    m = ch * PART_M + mm
                    gm = m_base + m
                    v = tot[mm] * fx.Float32(inv_hc)
                    out = is_lora.select(v * sigmoid_f32(v), tot[mm])
                    buf_copy_store(
                        packed_t,
                        writer.select(gm * n_pad + n, fx.Int32(packed_elems)),
                        out.to(fx.BFloat16),
                        elem=fx.BFloat16,
                    )

    @flyc.jit
    def launch(
        residual: fx.Tensor,
        block_output: fx.Tensor,
        injection: fx.Tensor,
        w_dn: fx.Tensor,
        norm_w: fx.Tensor,
        r2_out: fx.Tensor,
        rrms_out: fx.Tensor,
        partial: fx.Tensor,
        packed: fx.Tensor,
        counters: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            residual,
            block_output,
            injection,
            w_dn,
            norm_w,
            r2_out,
            rrms_out,
            partial,
            packed,
            counters,
        ).launch(
            grid=(n_pad // cols_per_block, m_groups, hc_count),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    return launch


@lru_cache(maxsize=64)
def _build_up_mix_grouped(
    hidden: int,
    hc_count: int,
    lowrank: int,
    w_len: int,
    m_rows: int,
    lora_stride: int,
    waves_per_block: int,
    m_groups: int = 1,
    w_bf16: bool = False,
):
    stream_dim = hidden // hc_count
    group = WAVE // hc_count
    assert WAVE % hc_count == 0 and hc_count & (hc_count - 1) == 0
    assert lowrank % (group * UP_VEC) == 0, f"lowrank={lowrank} % {group * UP_VEC}"
    assert stream_dim % waves_per_block == 0
    k_iters = lowrank // (group * UP_VEC)
    log2_group = int(math.log2(group))
    log2_hc = int(math.log2(hc_count))
    inv_hc = 1.0 / hc_count
    block_threads = waves_per_block * WAVE
    shared_w = w_len != hidden
    total_rows = m_groups * m_rows

    @flyc.kernel(
        name=f"gr_skinny_up_hc{hc_count}_hs{stream_dim}_r{lowrank}_m{m_rows}"
        f"_g{m_groups}_ls{lora_stride}_w{waves_per_block}"
        f"{'_wbf16' if w_bf16 else ''}",
        known_block_size=[block_threads, 1, 1],
    )
    def kernel(
        packed: fx.Tensor,  # [m_rows, lora_stride] bf16, lora is cols [0, lowrank)
        r2: fx.Tensor,  # [m_rows, hidden] bf16
        rrms: fx.Tensor,  # [m_rows, hc] f32
        w: fx.Tensor,  # [w_len] bf16 or f32
        w_up: fx.Tensor,  # [hidden, lowrank] bf16
        block_input: fx.Tensor,  # [m_rows, stream_dim] bf16
    ):
        tid = fx.thread_idx.x
        wid = tid // WAVE
        lane = tid % WAVE
        c = fx.block_idx.x * waves_per_block + wid
        mg = fx.block_idx.y
        m_base = mg * m_rows
        g = lane // group
        j = lane % group
        n = g * stream_dim + c

        lora_g = GTensor(packed, T.bf16, (1, total_rows * lora_stride))
        r2_g = GTensor(r2, T.bf16, (1, total_rows * hidden))
        rrms_g = GTensor(rrms, T.f32, (1, total_rows * hc_count))
        w_g = GTensor(w, T.bf16 if w_bf16 else T.f32, (1, w_len))
        wup_g = GTensor(w_up, T.bf16, (1, hidden * lowrank))
        out_g = GTensor(block_input, T.bf16, (1, total_rows * stream_dim))

        acc = [fx.Float32(0.0) for _ in range_constexpr(m_rows)]
        # All loads before the first use; see _build_down_fused.
        rs = [i * (group * UP_VEC) + j * UP_VEC for i in range_constexpr(k_iters)]
        wu_raw = [
            wup_g.load(n * lowrank + rs[i], vec_size=UP_VEC)
            for i in range_constexpr(k_iters)
        ]
        lo_raw = [
            [
                lora_g.load((m_base + m) * lora_stride + rs[i], vec_size=UP_VEC)
                for m in range_constexpr(m_rows)
            ]
            for i in range_constexpr(k_iters)
        ]
        wv_raw = w_g.load(c if shared_w else n, vec_size=1)
        wv = fx.BFloat16(wv_raw).to(fx.Float32) if w_bf16 else fx.Float32(wv_raw)
        rr_raw = [
            rrms_g.load((m_base + m) * hc_count + g, vec_size=1)
            for m in range_constexpr(m_rows)
        ]
        r2_raw = [
            r2_g.load((m_base + m) * hidden + n, vec_size=1)
            for m in range_constexpr(m_rows)
        ]
        for i in range_constexpr(k_iters):
            wu = fx.Vector(wu_raw[i]).to(fx.Float32)
            for m in range_constexpr(m_rows):
                lo = fx.Vector(lo_raw[i][m]).to(fx.Float32)
                for e in range_constexpr(UP_VEC):
                    acc[m] = acc[m] + lo[e] * wu[e]
        for sh in range_constexpr(log2_group):
            for m in range_constexpr(m_rows):
                acc[m] = acc[m] + fx.gpu.shuffle_xor(acc[m], group // (2 << sh), WAVE)

        onepw = fx.Float32(1.0) + wv
        mix = []
        for m in range_constexpr(m_rows):
            rr = rr_raw[m]
            r2v = fx.BFloat16(r2_raw[m]).to(fx.Float32)
            xn = fx.BFloat16(r2v * rr * onepw).to(fx.Float32)
            mix.append(sigmoid_f32(acc[m]) * xn)
        for sh in range_constexpr(log2_hc):
            for m in range_constexpr(m_rows):
                mix[m] = mix[m] + fx.gpu.shuffle_xor(mix[m], group << sh, WAVE)
        for m in range_constexpr(m_rows):
            gm = m_base + m
            out_g.store(
                gm * stream_dim + c,
                (mix[m] * fx.Float32(inv_hc)).to(fx.BFloat16),
                vec_size=1,
            )

    @flyc.jit
    def launch(
        packed: fx.Tensor,
        r2: fx.Tensor,
        rrms: fx.Tensor,
        w: fx.Tensor,
        w_up: fx.Tensor,
        block_input: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(packed, r2, rrms, w, w_up, block_input).launch(
            grid=(stream_dim // waves_per_block, m_groups, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    return launch


@lru_cache(maxsize=64)
def _build_up_mix_rows(
    hidden: int,
    hc_count: int,
    lowrank: int,
    w_len: int,
    m_rows: int,
    lora_stride: int,
    chan_per_block: int,
    m_groups: int = 1,
    w_bf16: bool = False,
):
    # RDNA4 form of _build_up_mix_grouped. A block is one wave32 per stream and
    # covers ``chan_per_block`` consecutive channels: each wave reads its rows of
    # w_up whole (32 lanes x 16 B = one 512 B row per load) and reduces the dots
    # across the wave. Waves are the unit that has to spread over the CUs, so a
    # wave owns one stream instead of all hc streams of a channel. The streams'
    # terms meet in LDS.
    wave = 32
    stream_dim = hidden // hc_count
    assert lowrank % DOWN_VEC == 0
    assert stream_dim % chan_per_block == 0
    k_iters = (lowrank + wave * DOWN_VEC - 1) // (wave * DOWN_VEC)
    ragged = lowrank != k_iters * wave * DOWN_VEC
    log2_wave = int(math.log2(wave))
    inv_hc = 1.0 / hc_count
    block_threads = hc_count * wave
    shared_w = w_len != hidden
    total_rows = m_groups * m_rows
    out_elems = total_rows * stream_dim
    n_terms = chan_per_block * m_rows
    assert n_terms <= wave

    @flyc.kernel(
        name=f"gr_skinny_up_rows_hc{hc_count}_hs{stream_dim}_r{lowrank}_m{m_rows}"
        f"_g{m_groups}_ls{lora_stride}_c{chan_per_block}"
        f"{'_wbf16' if w_bf16 else ''}",
        known_block_size=[block_threads, 1, 1],
    )
    def kernel(
        packed: fx.Tensor,  # [m_rows, lora_stride] bf16, lora is cols [0, lowrank)
        r2: fx.Tensor,  # [m_rows, hidden] bf16
        rrms: fx.Tensor,  # [m_rows, hc] f32
        w: fx.Tensor,  # [w_len] bf16 or f32
        w_up: fx.Tensor,  # [hidden, lowrank] bf16
        block_input: fx.Tensor,  # [m_rows, stream_dim] bf16
    ):
        tid = fx.thread_idx.x
        s = tid // wave  # stream of this wave
        lane = tid % wave
        c0 = fx.block_idx.x * chan_per_block
        m_base = fx.block_idx.y * m_rows

        @fx.struct
        class SharedStorage:
            terms: fx.Array[fx.Float32, hc_count * n_terms, 16]

        smem = fx.SharedAllocator().allocate(SharedStorage).terms.peek().ptr

        lora_g = GTensor(packed, T.bf16, (1, total_rows * lora_stride))
        r2_g = GTensor(r2, T.bf16, (1, total_rows * hidden))
        rrms_g = GTensor(rrms, T.f32, (1, total_rows * hc_count))
        w_g = GTensor(w, T.bf16 if w_bf16 else T.f32, (1, w_len))
        wup_g = GTensor(w_up, T.bf16, (1, hidden * lowrank))
        out_t = _bounded(block_input, fx.BFloat16, out_elems)

        # All loads before the first use; see _build_down_fused.
        ks = [i * wave * DOWN_VEC + lane * DOWN_VEC for i in range_constexpr(k_iters)]
        if const_expr(ragged):
            live = [k < fx.Int32(lowrank) for k in ks]
            ks = [lv.select(k, fx.Int32(0)) for lv, k in zip(live, ks)]
        wu_raw = [
            [
                wup_g.load(
                    (s * stream_dim + c0 + r) * lowrank + ks[i], vec_size=DOWN_VEC
                )
                for i in range_constexpr(k_iters)
            ]
            for r in range_constexpr(chan_per_block)
        ]
        lo_raw = [
            [
                lora_g.load((m_base + m) * lora_stride + ks[i], vec_size=DOWN_VEC)
                for m in range_constexpr(m_rows)
            ]
            for i in range_constexpr(k_iters)
        ]
        wv_raw = [
            w_g.load(c0 + r if shared_w else s * stream_dim + c0 + r, vec_size=1)
            for r in range_constexpr(chan_per_block)
        ]
        rr_raw = [
            rrms_g.load((m_base + m) * hc_count + s, vec_size=1)
            for m in range_constexpr(m_rows)
        ]
        r2_raw = [
            [
                r2_g.load((m_base + m) * hidden + s * stream_dim + c0 + r, vec_size=1)
                for m in range_constexpr(m_rows)
            ]
            for r in range_constexpr(chan_per_block)
        ]

        acc = [
            [fx.Float32(0.0) for _ in range_constexpr(m_rows)]
            for _ in range_constexpr(chan_per_block)
        ]
        for i in range_constexpr(k_iters):
            for m in range_constexpr(m_rows):
                lo = fx.Vector(lo_raw[i][m]).to(fx.Float32)
                for r in range_constexpr(chan_per_block):
                    wu = fx.Vector(wu_raw[r][i]).to(fx.Float32)
                    dot = fx.Float32(0.0)
                    for e in range_constexpr(DOWN_VEC):
                        dot = dot + lo[e] * wu[e]
                    if const_expr(ragged):
                        dot = live[i].select(dot, fx.Float32(0.0))
                    acc[r][m] = acc[r][m] + dot
        for sh in range_constexpr(log2_wave):
            for r in range_constexpr(chan_per_block):
                for m in range_constexpr(m_rows):
                    acc[r][m] = acc[r][m] + fx.gpu.shuffle_xor(
                        acc[r][m], wave // (2 << sh), wave
                    )

        # After the butterfly every lane holds the dots; lane 0 posts this
        # stream's gated terms.
        if lane == fx.Int32(0):
            for r in range_constexpr(chan_per_block):
                wv = (
                    fx.BFloat16(wv_raw[r]).to(fx.Float32)
                    if w_bf16
                    else fx.Float32(wv_raw[r])
                )
                for m in range_constexpr(m_rows):
                    r2v = fx.BFloat16(r2_raw[r][m]).to(fx.Float32)
                    xn = fx.BFloat16(r2v * rr_raw[m] * (fx.Float32(1.0) + wv)).to(
                        fx.Float32
                    )
                    fx.ptr_store(
                        sigmoid_f32(acc[r][m]) * xn,
                        smem + (s * n_terms + r * m_rows + m),
                    )
        fx.gpu.barrier()

        # Lane t of wave 0 sums the streams' terms of output (r, m) = (t // m_rows,
        # t % m_rows).
        writer = (s == fx.Int32(0)) & (lane < fx.Int32(n_terms))
        if writer:
            mix = fx.ptr_load(smem + lane, result_type=fx.Float32)
            for ss in range_constexpr(1, hc_count):
                mix = mix + fx.ptr_load(
                    smem + (ss * n_terms + lane), result_type=fx.Float32
                )
            r_out = lane // fx.Int32(m_rows)
            m_out = lane % fx.Int32(m_rows)
            buf_copy_store(
                out_t,
                (m_base + m_out) * stream_dim + c0 + r_out,
                (mix * fx.Float32(inv_hc)).to(fx.BFloat16),
                elem=fx.BFloat16,
            )

    @flyc.jit
    def launch(
        packed: fx.Tensor,
        r2: fx.Tensor,
        rrms: fx.Tensor,
        w: fx.Tensor,
        w_up: fx.Tensor,
        block_input: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(packed, r2, rrms, w, w_up, block_input).launch(
            grid=(stream_dim // chan_per_block, m_groups, 1),
            block=(block_threads, 1, 1),
            stream=stream,
        )

    return launch


# Temporary diagnostic override for comparing skinny schedules. It is not a
# supported tuning knob and may be removed once the schedule is finalized.
_COLS_PER_WAVE = int(os.environ.get("AITER_GR_SKINNY_COLS_PER_WAVE", "2"))


def _up_chan(m_rows: int, stream_dim: int) -> int:
    """Channels per block of the RDNA4 up kernel: lane t of wave 0 reduces one
    (channel, row) pair, so chan * m_rows <= one wave."""
    chan = UP_CHAN_RDNA
    while chan > 1 and (stream_dim % chan or chan * m_rows > 32):
        chan //= 2
    return chan


@lru_cache(maxsize=64)
def _skinny_supported(
    wave: int,
    hidden: int,
    n_pad: int,
    hc_count: int,
    lowrank: int,
    waves_per_block: int,
) -> bool:
    stream_dim = hidden // hc_count
    pow2 = hc_count > 0 and hc_count & (hc_count - 1) == 0
    # The wave32 up kernel owns whole w_up rows, not hc lane groups.
    up_ok = (
        lowrank % DOWN_VEC == 0
        if wave == 32
        else wave % hc_count == 0 and lowrank % ((wave // hc_count) * UP_VEC) == 0
    )
    return (
        pow2
        and up_ok
        and stream_dim % (wave * DOWN_VEC) == 0
        and n_pad % (waves_per_block * _COLS_PER_WAVE) == 0
        and stream_dim % waves_per_block == 0
    )


def skinny_supported(
    hidden: int, n_pad: int, hc_count: int, lowrank: int, waves_per_block: int = 4
) -> bool:
    """Whether both skinny builders accept this shape (mirrors their asserts)."""
    return _skinny_supported(
        wave_size(), hidden, n_pad, hc_count, lowrank, waves_per_block
    )


# Arrival-counter sets, least recently used first. Sets referenced by a captured
# CUDA graph are pinned for the process lifetime, since a graph may be replayed
# at any time; at most _MAX_PINNED_SETS are pinned. Unpinned sets are bounded by
# _MAX_COUNTER_SETS.
_COUNTERS: OrderedDict[tuple[int | None, int, int, int, int], torch.Tensor] = (
    OrderedDict()
)
_PINNED_COUNTERS: set[tuple[int | None, int, int, int, int]] = set()
_MAX_COUNTER_SETS = 64
_MAX_PINNED_SETS = 64


def _counters(
    device: torch.device,
    n_pad: int,
    hc_count: int,
    stream: int,
    m_groups: int = 1,
) -> torch.Tensor:
    # Counters advance modulo hc_count, so phases from different HC values must
    # never mix. Calls on one stream are serialized; separate streams need
    # separate storage so concurrently active invocations cannot race.
    # ``stream`` is the raw handle of the current stream (see ``stream_scope``),
    # so the zero-fill is ordered before the first launch that uses it, and an
    # evicted set returns to the allocator in that stream's order: no launch
    # still in flight can see it reused.
    key = (device.index, n_pad, m_groups, hc_count, stream)
    capturing = torch.cuda.is_current_stream_capturing()
    size = m_groups * n_pad * COUNTER_STRIDE
    if (
        capturing
        and key not in _PINNED_COUNTERS
        and len(_PINNED_COUNTERS) >= _MAX_PINNED_SETS
    ):
        # The zero-fill is captured with the launch, and the graph's pool owns
        # the buffer, as for the op's other temporaries.
        return torch.zeros(size, dtype=torch.int32, device=device)
    c = _COUNTERS.get(key)
    if c is None:
        c = torch.zeros(size, dtype=torch.int32, device=device)
        _COUNTERS[key] = c
        unpinned = [k for k in _COUNTERS if k not in _PINNED_COUNTERS]
        for old in unpinned[: max(0, len(unpinned) - _MAX_COUNTER_SETS)]:
            del _COUNTERS[old]
    else:
        _COUNTERS.move_to_end(key)
    if capturing:
        _PINNED_COUNTERS.add(key)
    return c


def release_counters() -> None:
    """Drop the counter sets no captured graph references.

    Graph-pinned sets are kept: a graph can be replayed at any time. Unpinned
    sets are freed in their stream's order, so this is safe with launches in
    flight.
    """
    for key in [k for k in _COUNTERS if k not in _PINNED_COUNTERS]:
        del _COUNTERS[key]


def skinny_two_kernel(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    inj_stride: int,
    w: torch.Tensor,
    w_up: torch.Tensor,
    w_down_merged: torch.Tensor,
    lowrank: int,
    hc_count: int,
    eps: float,
    stream: int,
    waves_per_block: int = 4,
    cols_per_wave: int | None = None,
    fold_w: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns ``(r2, block_input, packed)``; see the module docstring."""
    tokens, hidden = residual.shape
    stream_dim = hidden // hc_count
    n_pad = w_down_merged.shape[0]
    dev = residual.device
    combine = block_output is not None
    r2 = (
        torch.empty(tokens, hidden, dtype=torch.bfloat16, device=dev)
        if combine
        else residual
    )
    rrms = torch.empty(tokens, hc_count, dtype=torch.float32, device=dev)
    n_chunks = (tokens + PART_M - 1) // PART_M
    partial = torch.empty(
        hc_count, n_pad, n_chunks * PART_M, dtype=torch.float32, device=dev
    )
    packed = torch.empty(tokens, n_pad, dtype=torch.bfloat16, device=dev)
    x = torch.empty(tokens, stream_dim, dtype=torch.bfloat16, device=dev)

    if cols_per_wave is None:
        cols_per_wave = _COLS_PER_WAVE
    rdna = is_skinny_only_arch()
    down = _build_down_fused(
        hidden,
        n_pad,
        hc_count,
        lowrank,
        tokens,
        float(eps),
        inj_stride,
        waves_per_block,
        cols_per_wave,
        combine=combine,
        fold_w=fold_w,
        w_len=w.numel(),
        w_bf16=w.dtype == torch.bfloat16,
        rdna=rdna,
    )
    up = (_build_up_mix_rows if rdna else _build_up_mix_grouped)(
        hidden,
        hc_count,
        lowrank,
        w.numel(),
        tokens,
        n_pad,
        _up_chan(tokens, stream_dim) if rdna else waves_per_block,
        w_bf16=w.dtype == torch.bfloat16,
    )
    fxs = fx.Stream(stream)
    _run_compiled(
        down,
        residual,
        block_output if combine else residual,
        injection if combine else residual,
        w_down_merged,
        w,
        r2,
        rrms,
        partial,
        packed,
        _counters(dev, n_pad, hc_count, stream),
        fxs,
    )
    _run_compiled(up, packed, r2, rrms, w, w_up, x, fxs)
    return r2, x, packed


def skinny_chunked_two_kernel(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    inj_stride: int,
    w: torch.Tensor,
    w_up: torch.Tensor,
    w_down_merged: torch.Tensor,
    lowrank: int,
    hc_count: int,
    eps: float,
    stream: int,
    chunk_m: int = 4,
    waves_per_block: int = 4,
    cols_per_wave: int | None = None,
    fold_w: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run low-prefill GEMV in independent ``chunk_m`` row groups.

    Mapping row groups onto ``grid.y`` bounds each wave's accumulator count and
    increases parallelism. Groups reread weights to avoid 64-row MMA padding.
    """
    tokens, hidden = residual.shape
    assert tokens % chunk_m == 0
    m_groups = tokens // chunk_m
    stream_dim = hidden // hc_count
    n_pad = w_down_merged.shape[0]
    dev = residual.device
    combine = block_output is not None
    r2 = (
        torch.empty(tokens, hidden, dtype=torch.bfloat16, device=dev)
        if combine
        else residual
    )
    rrms = torch.empty(tokens, hc_count, dtype=torch.float32, device=dev)
    n_chunks = (chunk_m + PART_M - 1) // PART_M
    partial = torch.empty(
        m_groups,
        hc_count,
        n_pad,
        n_chunks * PART_M,
        dtype=torch.float32,
        device=dev,
    )
    packed = torch.empty(tokens, n_pad, dtype=torch.bfloat16, device=dev)
    x = torch.empty(tokens, stream_dim, dtype=torch.bfloat16, device=dev)

    if cols_per_wave is None:
        cols_per_wave = _COLS_PER_WAVE
    rdna = is_skinny_only_arch()
    down = _build_down_fused(
        hidden,
        n_pad,
        hc_count,
        lowrank,
        chunk_m,
        float(eps),
        inj_stride,
        waves_per_block,
        cols_per_wave,
        m_groups,
        combine=combine,
        fold_w=fold_w,
        w_len=w.numel(),
        w_bf16=w.dtype == torch.bfloat16,
        rdna=rdna,
    )
    up = (_build_up_mix_rows if rdna else _build_up_mix_grouped)(
        hidden,
        hc_count,
        lowrank,
        w.numel(),
        chunk_m,
        n_pad,
        _up_chan(chunk_m, stream_dim) if rdna else waves_per_block,
        m_groups,
        w.dtype == torch.bfloat16,
    )
    fxs = fx.Stream(stream)
    _run_compiled(
        down,
        residual,
        block_output if combine else residual,
        injection if combine else residual,
        w_down_merged,
        w,
        r2,
        rrms,
        partial,
        packed,
        _counters(dev, n_pad, hc_count, stream, m_groups),
        fxs,
    )
    _run_compiled(up, packed, r2, rrms, w, w_up, x, fxs)
    return r2, x, packed
