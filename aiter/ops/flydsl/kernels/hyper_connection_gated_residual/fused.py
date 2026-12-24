# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Single-launch persistent Gated Residual decode kernel for RDNA4 (wave32).

One launch runs combine + RMS + down GEMV + SiLU + up GEMV + gated mean. A block
is ``hc`` waves, one per stream. Block ``b < B`` owns two columns of the merged
down weight (every stream's slice of them, so the stream sum stays in LDS) and
16 channels of every stream's up weight. The blocks meet once, at a counter:

1. each block streams its down columns, sums the streams in LDS, applies SiLU,
   stores the two bf16-rounded results as one 16-byte slot (SCOPE_DEV) and
   arrives with a release RMW;
2. right after the local down phase and before the wait, every wave issues its
   loads of the up rows, so the second weight stream is in flight while the
   other blocks finish the first;
3. after an acquire, each wave gathers the low-rank vector from the slots and
   finishes the up dots and the gated mean.

The extra blocks ``b >= B`` compute the inject columns and write them to
``packed`` directly; they take no part in the counter. The counter is never
reset: every launch adds ``B`` (a power of two), so the epoch base is the value
seen at entry with the low bits cleared, and the wait is ``counter - base >= B``.
That needs every block of the grid to be resident at once; see
:func:`fused_supported`.

The GEMVs use ``v_dot2_f32_bf16`` on the packed bf16 operands, so neither the
weights nor ``r2`` nor the low-rank vector is unpacked to fp32 first.
"""

import math
from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import arith, const_expr, range_constexpr
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.act import sigmoid_f32
from aiter.ops.flydsl.kernels.communication_ops_utils import (
    atomic_add_agent,
    fence_agent_acquire,
    fence_agent_release,
    load_i32_global_agent,
)
from aiter.ops.flydsl.kernels.tensor_shim import (
    GTensor,
    _run_compiled,
    buf_copy_load,
    buf_copy_store,
)

from .skinny import CPOL_AGENT, DOWN_VEC, _bounded, _counters

WAVE = 32
COLS = 2  # merged-weight columns per block
CHAN = WAVE // 2  # up channels per wave: the reduce-scatter leaves one per lane pair
PAIRS = DOWN_VEC // 2  # bf16 pairs per 16-byte chunk
# Waves per SIMD a 256-VGPR kernel is guaranteed (1536 VGPRs / 256), and SIMDs
# per WGP: the residency bound below needs no per-kernel register count.
MIN_WAVES_PER_SIMD = 6
SIMDS_PER_WGP = 4
# Measured: faster than both the Triton chain and the two-kernel schedule through
# M=7; at M=8 the accumulators spill and the chain is faster.
FUSED_MAX_M = 7


@flyc.jit
def _spin_epoch(addr_i64, base, n_blocks):
    """Spin until the counter has advanced ``n_blocks`` past ``base``."""
    cur = fx.Int32(load_i32_global_agent(addr_i64))
    while (cur - base) < fx.Int32(n_blocks):
        fx.rocdl.s_sleep(1)
        cur = fx.Int32(load_i32_global_agent(addr_i64))
    return cur


def _pair(vec, j):
    """Elements ``2j, 2j+1`` of a bf16 vector, as the operand of a dot2."""
    return vec.shuffle(vec, [2 * j, 2 * j + 1])


def _dot2(a, b, c):
    return fx.Float32(_rocdl.fdot2_f32_bf16_(T.f32, a, b, arith.unwrap(c), clamp=False))


def _reduce_scatter(vals, lane):
    """Sum each of the 16 per-lane values over the wave; lane ``l`` and ``l ^ 1``
    both end up with the sum of value ``l >> 1`` (16 shuffles, not 80)."""
    cur = vals
    off = WAVE // 2
    while len(cur) > 1:
        half = len(cur) // 2
        hi = (lane & fx.Int32(off)) != fx.Int32(0)
        cur = [
            hi.select(cur[half + r], cur[r])
            + fx.gpu.shuffle_xor(hi.select(cur[r], cur[half + r]), off, WAVE)
            for r in range(half)
        ]
        off //= 2
    return cur[0] + fx.gpu.shuffle_xor(cur[0], 1, WAVE)


def _geometry(hidden, hc_count, lowrank):
    stream_dim = hidden // hc_count
    n_blocks = lowrank // COLS
    chan = stream_dim // n_blocks if n_blocks else 0
    return stream_dim, n_blocks, chan


def _n_blocks_grid(n_blocks, n_inj):
    return n_blocks + (n_inj + COLS - 1) // COLS


def resident_block_limit(device: torch.device, waves_per_block: int) -> int:
    """Blocks that are guaranteed co-resident on an otherwise idle device.

    Assumes at most 256 VGPRs per wave and negligible LDS, and that a block's
    waves spread evenly over the SIMDs of a WGP.
    """
    # HIP counts WGPs on gfx12 (32 on a 64-CU R9700).
    wgps = torch.cuda.get_device_properties(device).multi_processor_count
    per_wgp = SIMDS_PER_WGP * MIN_WAVES_PER_SIMD // waves_per_block
    return wgps * per_wgp


def fused_supported(
    hidden: int,
    n_pad: int,
    hc_count: int,
    lowrank: int,
    tokens: int,
    need_inj: bool,
    device: torch.device,
) -> bool:
    """Whether the single-launch kernel can run this shape on ``device``."""
    if hc_count <= 0 or hidden % hc_count or lowrank <= 0 or lowrank % COLS:
        return False
    stream_dim, n_blocks, chan = _geometry(hidden, hc_count, lowrank)
    grid = _n_blocks_grid(n_blocks, hc_count if need_inj else 0)
    return (
        1 <= tokens <= FUSED_MAX_M
        and hc_count & (hc_count - 1) == 0
        and n_blocks & (n_blocks - 1) == 0
        and lowrank % (WAVE * DOWN_VEC) == 0
        and stream_dim % (WAVE * DOWN_VEC) == 0
        and chan == CHAN
        and n_pad >= COLS * grid
        and grid <= resident_block_limit(device, hc_count)
    )


@lru_cache(maxsize=32)
def _build_fused(
    hidden: int,
    n_pad: int,
    hc_count: int,
    lowrank: int,
    w_len: int,
    m_rows: int,
    eps: float,
    inj_stride: int,
    n_inj: int,
    combine: bool = True,
    w_bf16: bool = True,
):
    stream_dim, n_blocks, chan = _geometry(hidden, hc_count, lowrank)
    per_iter = WAVE * DOWN_VEC
    iters = stream_dim // per_iter
    k_iters = lowrank // per_iter
    # Rows whose up dots are accumulated together: bounds the accumulators.
    up_group = 4 if m_rows <= 4 else 2
    # Iterations of loads in flight: all of them while the registers allow.
    depth = iters if m_rows <= 2 else max(1, iters // (2 if m_rows <= 4 else 4))
    block_threads = hc_count * WAVE
    grid_x = _n_blocks_grid(n_blocks, n_inj)
    n_valid = lowrank + n_inj
    log2_wave = int(math.log2(WAVE))
    inv_hc = 1.0 / hc_count
    inv_hs = 1.0 / stream_dim
    shared_w = w_len != hidden
    r2_elems = m_rows * hidden
    packed_elems = m_rows * n_pad
    slot_elems = m_rows * n_blocks * 4
    out_elems = m_rows * stream_dim
    dn_elems = hc_count * COLS * m_rows
    smem_elems = dn_elems + hc_count * m_rows * chan
    slots_per_lane = DOWN_VEC // COLS

    @flyc.kernel(
        name=f"gr_fused_hc{hc_count}_h{hidden}_np{n_pad}_r{lowrank}_m{m_rows}"
        f"_is{inj_stride}_ni{n_inj}{'' if combine else '_nocomb'}"
        f"{'_wbf16' if w_bf16 else '_wf32'}",
        known_block_size=[block_threads, 1, 1],
    )
    def kernel(
        residual: fx.Tensor,  # [m_rows, hidden] bf16
        block_output: fx.Tensor,  # [m_rows, stream_dim] bf16
        injection: fx.Tensor,  # [m_rows, hc] bf16, row stride inj_stride
        w_dn: fx.Tensor,  # [n_pad, hidden] bf16, (1+w) folded in
        norm_w: fx.Tensor,  # [w_len] bf16 or f32
        w_up: fx.Tensor,  # [hidden, lowrank] bf16
        r2_out: fx.Tensor,  # [m_rows, hidden] bf16
        packed: fx.Tensor,  # [m_rows, n_pad] bf16, only the inject columns
        slots: fx.Tensor,  # [m_rows, n_blocks, 4] i32
        counters: fx.Tensor,  # [n_blocks * 32] i32, persistent
        x_out: fx.Tensor,  # [m_rows, stream_dim] bf16
    ):
        tid = fx.thread_idx.x
        s = tid // WAVE  # stream of this wave
        lane = tid % WAVE
        b = fx.block_idx.x
        is_reg = b < fx.Int32(n_blocks)
        n0 = b * COLS
        c0 = is_reg.select(b, fx.Int32(0)) * chan

        @fx.struct
        class SharedStorage:
            buf: fx.Array[fx.Float32, smem_elems, 16]

        smem = fx.SharedAllocator().allocate(SharedStorage).buf.peek().ptr

        cnt_addr = fx.Int64(fx.ptrtoint(fx.get_iter(counters)))
        # This block has not arrived yet, so the counter is below base + n_blocks.
        base = fx.Int32(load_i32_global_agent(cnt_addr)) & fx.Int32(-n_blocks)

        res_g = GTensor(residual, T.bf16, (1, r2_elems))
        y_g = GTensor(block_output, T.bf16, (1, m_rows * stream_dim))
        inj_g = GTensor(injection, T.bf16, (1, m_rows * inj_stride))
        w_g = GTensor(w_dn, T.bf16, (1, n_pad * hidden))
        wup_g = GTensor(w_up, T.bf16, (1, hidden * lowrank))
        nw_g = GTensor(norm_w, T.bf16 if w_bf16 else T.f32, (1, w_len))
        r2_t = _bounded(r2_out, fx.BFloat16, r2_elems, DOWN_VEC)
        packed_t = _bounded(packed, fx.BFloat16, packed_elems)
        slot_t4 = _bounded(slots, fx.Int32, slot_elems, 4)
        slot_t1 = _bounded(slots, fx.Int32, slot_elems)
        out_t = _bounded(x_out, fx.BFloat16, out_elems)

        is_b0 = b == fx.Int32(0)

        gate = []
        if const_expr(combine):
            for m in range_constexpr(m_rows):
                iv = fx.BFloat16(inj_g.load(m * inj_stride + s, vec_size=1)).to(
                    fx.Float32
                )
                gate.append(fx.Float32(2.0) * sigmoid_f32(iv * fx.Float32(inv_hc)))

        acc = [
            [fx.Float32(0.0) for _ in range_constexpr(m_rows)]
            for _ in range_constexpr(COLS)
        ]
        sq = [fx.Float32(0.0) for _ in range_constexpr(m_rows)]
        ks = [i * per_iter + lane * DOWN_VEC for i in range_constexpr(iters)]

        def issue(i):
            # Loads return in order, so each iteration's are issued together.
            w = [
                w_g.load((n0 + cc) * hidden + s * stream_dim + ks[i], vec_size=DOWN_VEC)
                for cc in range_constexpr(COLS)
            ]
            r = [
                res_g.load(m * hidden + s * stream_dim + ks[i], vec_size=DOWN_VEC)
                for m in range_constexpr(m_rows)
            ]
            y = [
                y_g.load(m * stream_dim + ks[i], vec_size=DOWN_VEC)
                for m in range_constexpr(m_rows if combine else 0)
            ]
            return w, r, y

        pend = {i: issue(i) for i in range(depth)}
        # Without this the scheduler trades the loads' overlap for occupancy.
        fx.rocdl.sched_barrier(0)
        for i in range_constexpr(iters):
            w_raw_i, r_raw_i, y_raw_i = pend.pop(i)
            if i + depth < iters:
                pend[i + depth] = issue(i + depth)
            wv = [fx.Vector(w_raw_i[cc]) for cc in range_constexpr(COLS)]
            for m in range_constexpr(m_rows):
                if const_expr(combine):
                    rv = fx.Vector(r_raw_i[m]).to(fx.Float32)
                    yv = fx.Vector(y_raw_i[m]).to(fx.Float32)
                    comb = [rv[e] + yv[e] * gate[m] for e in range_constexpr(DOWN_VEC)]
                    cb = fx.Vector.from_elements(comb, dtype=fx.Float32).to(fx.BFloat16)
                    buf_copy_store(
                        r2_t,
                        is_b0.select(
                            m * hidden + s * stream_dim + ks[i], fx.Int32(r2_elems)
                        ),
                        cb,
                        elem=fx.BFloat16,
                        unit_elems=DOWN_VEC,
                    )
                else:
                    cb = fx.Vector(r_raw_i[m])
                for j in range_constexpr(PAIRS):
                    cp = _pair(cb, j)
                    sq[m] = _dot2(cp, cp, sq[m])
                    for cc in range_constexpr(COLS):
                        acc[cc][m] = _dot2(cp, _pair(wv[cc], j), acc[cc][m])

        for sh in range_constexpr(log2_wave):
            off = WAVE // (2 << sh)
            for m in range_constexpr(m_rows):
                sq[m] = sq[m] + fx.gpu.shuffle_xor(sq[m], off, WAVE)
                for cc in range_constexpr(COLS):
                    acc[cc][m] = acc[cc][m] + fx.gpu.shuffle_xor(acc[cc][m], off, WAVE)

        rstds = [
            fmath.rsqrt(sq[m] * fx.Float32(inv_hs) + fx.Float32(eps))
            for m in range_constexpr(m_rows)
        ]
        if lane == fx.Int32(0):
            for cc in range_constexpr(COLS):
                for m in range_constexpr(m_rows):
                    fx.ptr_store(
                        acc[cc][m] * rstds[m],
                        smem + ((s * COLS + cc) * m_rows + m),
                    )
        fx.gpu.barrier()

        # Wave 0 sums the streams (lane = row), finishes the SiLU and publishes.
        if s == fx.Int32(0):
            in_m = lane < fx.Int32(m_rows)
            mm = in_m.select(lane, fx.Int32(0))
            outs = []
            for cc in range_constexpr(COLS):
                tot = fx.ptr_load(smem + (cc * m_rows + mm), result_type=fx.Float32)
                for ss in range_constexpr(1, hc_count):
                    tot = tot + fx.ptr_load(
                        smem + ((ss * COLS + cc) * m_rows + mm),
                        result_type=fx.Float32,
                    )
                v = tot * fx.Float32(inv_hc)
                n = n0 + cc
                outs.append((n < fx.Int32(lowrank)).select(v * sigmoid_f32(v), tot))
            if is_reg:
                # The lora is consumed as bf16 downstream; round it here.
                bf_pair = fx.Vector.from_elements(outs, dtype=fx.Float32).to(
                    fx.BFloat16
                )
                pub = fx.Vector.from_elements(
                    [bf_pair.bitcast(fx.Int32)[0]] + [fx.Int32(0)] * 3,
                    dtype=fx.Int32,
                )
                buf_copy_store(
                    slot_t4,
                    in_m.select((mm * n_blocks + b) * 4, fx.Int32(slot_elems)),
                    pub,
                    elem=fx.Int32,
                    unit_elems=4,
                    cache_modifier=CPOL_AGENT,
                )
                if lane == fx.Int32(0):
                    fence_agent_release()
                    atomic_add_agent(cnt_addr, fx.Int32(1))
            if b >= fx.Int32(n_blocks):
                for cc in range_constexpr(COLS):
                    n = n0 + cc
                    buf_copy_store(
                        packed_t,
                        (in_m & (n < fx.Int32(n_valid))).select(
                            mm * n_pad + n, fx.Int32(packed_elems)
                        ),
                        outs[cc].to(fx.BFloat16),
                        elem=fx.BFloat16,
                    )

        # Issued after wave 0's release: that fence waits for every load the
        # wave has outstanding. Inject blocks load block 0's rows, unused.
        ch = lane // fx.Int32(2)  # the channel this lane pair ends up with
        wu_raw = [
            [
                wup_g.load(
                    (s * stream_dim + c0 + r) * lowrank + ks[i], vec_size=DOWN_VEC
                )
                for i in range_constexpr(k_iters)
            ]
            for r in range_constexpr(chan)
        ]
        rc_raw = [
            res_g.load(m * hidden + s * stream_dim + c0 + ch, vec_size=1)
            for m in range_constexpr(m_rows)
        ]
        yc_raw = [
            y_g.load(m * stream_dim + c0 + ch, vec_size=1)
            for m in range_constexpr(m_rows if combine else 0)
        ]
        wc_raw = nw_g.load(
            (c0 + ch) if shared_w else (s * stream_dim + c0 + ch), vec_size=1
        )

        if is_reg:
            _spin_epoch(cnt_addr, base, n_blocks)
            fence_agent_acquire()

            # lo[i][m]: the 8 lora values of this lane's k chunk, as bf16.
            lo = []
            for i in range_constexpr(k_iters):
                row = []
                for m in range_constexpr(m_rows):
                    words = []
                    for j in range_constexpr(slots_per_lane):
                        slot = (
                            m * n_blocks
                            + i * (per_iter // COLS)
                            + lane * slots_per_lane
                            + j
                        )
                        words.append(
                            buf_copy_load(
                                slot_t1,
                                slot * 4,
                                elem=fx.Int32,
                                cache_modifier=CPOL_AGENT,
                            )
                        )
                    row.append(
                        fx.Vector.from_elements(words, dtype=fx.Int32).bitcast(
                            fx.BFloat16
                        )
                    )
                lo.append(row)
            wc = fx.BFloat16(wc_raw).to(fx.Float32) if w_bf16 else fx.Float32(wc_raw)
            for g in range_constexpr((m_rows + up_group - 1) // up_group):
                rows = list(range(g * up_group, min(m_rows, (g + 1) * up_group)))
                dots = {m: [fx.Float32(0.0) for _ in range(chan)] for m in rows}
                for i in range_constexpr(k_iters):
                    for r in range_constexpr(chan):
                        wu = fx.Vector(wu_raw[r][i])
                        for j in range_constexpr(PAIRS):
                            wp = _pair(wu, j)
                            for m in rows:
                                dots[m][r] = _dot2(_pair(lo[i][m], j), wp, dots[m][r])
                for m in rows:
                    a = _reduce_scatter(dots[m], lane)
                    rv = fx.BFloat16(rc_raw[m]).to(fx.Float32)
                    if const_expr(combine):
                        yv = fx.BFloat16(yc_raw[m]).to(fx.Float32)
                        rv = (rv + yv * gate[m]).to(fx.BFloat16).to(fx.Float32)
                    xn = fx.BFloat16(rv * rstds[m] * (fx.Float32(1.0) + wc)).to(
                        fx.Float32
                    )
                    fx.ptr_store(
                        sigmoid_f32(a) * xn,
                        smem + (dn_elems + (s * m_rows + m) * chan + ch),
                    )
            fx.gpu.barrier()

            if s == fx.Int32(0):
                n_terms = chan * m_rows
                for q in range_constexpr((n_terms + WAVE - 1) // WAVE):
                    t_raw = lane + q * WAVE
                    live = t_raw < fx.Int32(n_terms)
                    t = live.select(t_raw, fx.Int32(0))
                    m_out = t // fx.Int32(chan)
                    r_out = t % fx.Int32(chan)
                    mix = fx.ptr_load(
                        smem + (dn_elems + m_out * chan + r_out),
                        result_type=fx.Float32,
                    )
                    for ss in range_constexpr(1, hc_count):
                        mix = mix + fx.ptr_load(
                            smem + (dn_elems + (ss * m_rows + m_out) * chan + r_out),
                            result_type=fx.Float32,
                        )
                    buf_copy_store(
                        out_t,
                        live.select(
                            m_out * stream_dim + c0 + r_out, fx.Int32(out_elems)
                        ),
                        (mix * fx.Float32(inv_hc)).to(fx.BFloat16),
                        elem=fx.BFloat16,
                    )

    @flyc.jit
    def launch(
        residual: fx.Tensor,
        block_output: fx.Tensor,
        injection: fx.Tensor,
        w_dn: fx.Tensor,
        norm_w: fx.Tensor,
        w_up: fx.Tensor,
        r2_out: fx.Tensor,
        packed: fx.Tensor,
        slots: fx.Tensor,
        counters: fx.Tensor,
        x_out: fx.Tensor,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        kernel(
            residual,
            block_output,
            injection,
            w_dn,
            norm_w,
            w_up,
            r2_out,
            packed,
            slots,
            counters,
            x_out,
        ).launch(grid=(grid_x, 1, 1), block=(block_threads, 1, 1), stream=stream)

    return launch


def skinny_fused(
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
    need_inj: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns ``(r2, block_input, packed)``; only the inject columns of
    ``packed`` are written, and only when ``need_inj``. ``w_down_merged`` must
    have ``(1 + w)`` folded in."""
    tokens, hidden = residual.shape
    stream_dim, n_blocks, _ = _geometry(hidden, hc_count, lowrank)
    n_pad = w_down_merged.shape[0]
    dev = residual.device
    combine = block_output is not None
    r2 = (
        torch.empty(tokens, hidden, dtype=torch.bfloat16, device=dev)
        if combine
        else residual
    )
    packed = torch.empty(tokens, n_pad, dtype=torch.bfloat16, device=dev)
    slots = torch.empty(tokens, n_blocks, 4, dtype=torch.int32, device=dev)
    x = torch.empty(tokens, stream_dim, dtype=torch.bfloat16, device=dev)
    kernel = _build_fused(
        hidden,
        n_pad,
        hc_count,
        lowrank,
        w.numel(),
        tokens,
        float(eps),
        inj_stride,
        hc_count if need_inj else 0,
        combine=combine,
        w_bf16=w.dtype == torch.bfloat16,
    )
    _run_compiled(
        kernel,
        residual,
        block_output if combine else residual,
        injection if combine else residual,
        w_down_merged,
        w,
        w_up,
        r2,
        packed,
        slots,
        # hc_count=0 keys the arrival counters of this kernel apart from the
        # two-kernel schedule's, whose phase is per column.
        _counters(dev, n_blocks, 0, stream),
        x,
        fx.Stream(stream),
    )
    return r2, x, packed
