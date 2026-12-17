# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Triton kernels of the fused all-reduce + residual add + RMSNorm op
(aiter/ops/triton/comms/fused/all_reduce_add_rmsnorm.py): plain Triton,
Triton 3.4+, gfx950.

Kernel 1, the Lamport all-reduce of x plus the residual, writes residual_out
(bf16), in one of two modes:
  _ar_ws_kernel (one-shot): every rank pushes its chunk to every peer, then sums
            all ranks + the residual.
  _ar_ws2_kernel (two-shot): the flat tensor is cut into NGPU parts; rank p owns
            part p. Phase 1 pushes chunk j of part p to rank p; the owner sums
            it + the residual and pushes the result to every peer (phase 2).
            FP8_GATHER packs phase 2 with one fp32 scale per 128 values.
            Every rank receives ~2 (n-1)/n of the data instead of n-1 copies.
Both use a wave split, as aiter CAR: a [NGPU, BLK] tile with num_warps = NGPU,
so wave g handles GPU g (one push, one poll, one re-arm a lane).
Kernel 2, _norm_kernel: local RMSNorm of residual_out, one program per row,
bf16 or static-scale fp8 out.

Polls are cache-volatile loads (cache_modifier=".cv").
Pushes are write-through stores (cache_modifier=".wt"): the inbox is uncached
on its owner, but the sender's IPC mapping can hold a pushed line in the
sender's L2 until eviction or kernel end. 2 ranks waiting for each other then
never see each other's data: an intermittent deadlock (2026-11-16).

Protocol details: uncached inboxes filled with 0xFFFF,
senders turn 0xFFFF halves into 0x7FFF, a value has arrived when it is not
0xFFFF, 3 rotating buffers, program j owns fixed positions and one round
counter, 16-byte polls (plain load + empty asm with a memory clobber),
offset and pointer hints so every access stays 16 bytes.

Exact inbox of each rank, int32 words: [one-shot | two-shot phase 1 | phase 2],
each [3 buffers][NGPU sources][SLOT words]. FP8 uses a separate two-shot
inbox with SLOT // 2 payload words and SLOT // 64 scales per phase-2 slot.
"""

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.common.comms_gfx950 import (
    ERROR_BYTES,
    fail_record,
    no_deadline,
    wait_state,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

ONE, TWO = 1, 2
QBLK = 256  # words per chunk (phase 1)
SCALE_TILE: tl.constexpr = tl.constexpr(32)
# poll sites of the error record
SITE_REDUCE_SCATTER: tl.constexpr = tl.constexpr(1)
SITE_SCALES: tl.constexpr = tl.constexpr(2)
SITE_DATA: tl.constexpr = tl.constexpr(3)


@triton.jit(repr=make_kernel_repr("_clear_round_counters", ["BLOCK"]))
def _clear_round_counters(cnt_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(cnt_ptr + offsets, 0, mask=offsets < n)


@triton.jit
def _pick(B0, B1, B2, B3, B4, B5, B6, B7, G: tl.constexpr):
    r = B0
    if G == 1:
        r = B1
    if G == 2:
        r = B2
    if G == 3:
        r = B3
    if G == 4:
        r = B4
    if G == 5:
        r = B5
    if G == 6:
        r = B6
    if G == 7:
        r = B7
    return r


@triton.jit
def _aptr(addr):
    return tl.multiple_of(addr.to(tl.pointer_type(tl.int32)), 16)


@triton.jit
def _hint(offs):
    return tl.max_contiguous(tl.multiple_of(offs, 4), 4)


@triton.jit
def _sentinel(w):
    return ((w & 0xFFFF) == 0xFFFF) | ((w & -65536) == -65536)


@triton.jit
def _canon(w):
    # never send the sentinel: 0xFFFF halves become 0x7FFF (both bf16 NaN)
    lo = w & 0xFFFF
    hi = w & -65536
    lo = tl.where(lo == 0xFFFF, 0x7FFF, lo)
    hi = tl.where(hi == -65536, 0x7FFF0000, hi)
    return hi | lo


@triton.jit
def _lo(w):
    return (w << 16).to(tl.float32, bitcast=True)


@triton.jit
def _hi(w):
    return (w & -65536).to(tl.float32, bitcast=True)


@triton.jit
def _pack(f_lo, f_hi):
    return (f_hi.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) << 16) | (
        f_lo.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    )


@triton.jit
def _bases_vec(B0, B1, B2, B3, B4, B5, B6, B7, NGPU: tl.constexpr):
    # [NGPU] int64 vector of the ranks' inbox bases
    g = tl.arange(0, NGPU)
    v = tl.zeros([NGPU], dtype=tl.int64) + B0
    v = tl.where(g == 1, B1, v)
    v = tl.where(g == 2, B2, v)
    v = tl.where(g == 3, B3, v)
    v = tl.where(g == 4, B4, v)
    v = tl.where(g == 5, B5, v)
    v = tl.where(g == 6, B6, v)
    v = tl.where(g == 7, B7, v)
    return v


# repr: the config constants (not RANK / SLOT / BASE: per rank or per size)
_ar_ws_kernel_repr = make_kernel_repr("_ar_ws_kernel", ["NGPU", "BLK", "HAS_RES"])


@triton.jit(repr=_ar_ws_kernel_repr)
def _ar_ws_kernel(
    x_ptr,
    res_ptr,
    res_out_ptr,
    cnt_ptr,
    nw,
    B0,
    B1,
    B2,
    B3,
    B4,
    B5,
    B6,
    B7,
    RANK: tl.constexpr,
    NGPU: tl.constexpr,
    SLOT: tl.constexpr,
    BLK: tl.constexpr,
    HAS_RES: tl.constexpr,
):
    # One-shot with aiter's wave split: a [NGPU, BLK] tile, row g = GPU g.
    # With num_warps = NGPU and 4 words per lane, wave g owns row g, so each
    # lane pushes once, polls once and re-arms once. Row RANK is this rank's
    # x. Rows are not rotated: every rank sums in the same order, same bits.
    pid = tl.program_id(0)
    g = tl.arange(0, NGPU)[:, None]  # [NGPU, 1]
    loc = _hint(pid * BLK + tl.arange(0, BLK))  # [BLK]
    loc2 = g * 0 + loc[None, :]  # [NGPU, BLK]
    m = loc < nw
    m2 = loc2 < nw
    peer = (g != RANK) & m2
    c = tl.load(cnt_ptr + pid)
    BUF: tl.constexpr = NGPU * SLOT
    bases = _bases_vec(B0, B1, B2, B3, B4, B5, B6, B7, NGPU)[:, None]
    me = _aptr(_pick(B0, B1, B2, B3, B4, B5, B6, B7, RANK))

    xw = tl.load(x_ptr + loc, mask=m, other=0)  # [BLK]
    x2 = g * 0 + xw[None, :]  # [NGPU, BLK]
    # push: wave g sends x to GPU g, slot [c][RANK]
    dst = tl.multiple_of(
        (bases + (c * BUF + RANK * SLOT) * 4).to(tl.pointer_type(tl.int32)), [16, 1]
    )
    tl.store(dst + loc2, _canon(x2), mask=peer, cache_modifier=".wt")
    # poll: wave g reads slot [c][g] of my inbox; carry the values
    src = me + c * BUF + g * SLOT + loc2
    # unmasked polls (slots are allocated in full; a tail mask miscompiled,
    # see aiter/ops/triton/triton_ar), a barrier per iteration (shared reduction scratch)
    w = tl.load(src, cache_modifier=".cv")
    while tl.sum(tl.sum((_sentinel(w) & peer).to(tl.int32), axis=1), axis=0) > 0:
        tl.debug_barrier()
        w = tl.load(src, cache_modifier=".cv")
    w = tl.where(g == RANK, x2, w)
    lo = tl.sum(_lo(w), axis=0)  # [BLK]
    hi = tl.sum(_hi(w), axis=0)
    if HAS_RES:
        rw = tl.load(res_ptr + loc, mask=m, other=0)
        lo += _lo(rw)
        hi += _hi(rw)
    tl.store(res_out_ptr + loc, _pack(lo, hi), mask=m)
    # re-arm buffer (c+2)%3: wave g rewrites slot g
    full = tl.full([NGPU, BLK], -1, tl.int32)
    tl.store(
        me + ((c + 2) % 3) * BUF + g * SLOT + loc2,
        full,
        mask=(g != RANK),
        cache_modifier=".wt",
    )
    tl.debug_barrier()
    tl.store(cnt_ptr + pid, (c + 1) % 3)


@triton.jit
def _pack_fp8_chunk(red, res_out_ptr, gme, active, BLK: tl.constexpr):
    """Round-trip the owner's output through the same FP8 representation as its peers."""
    G: tl.constexpr = BLK // 64
    QW: tl.constexpr = BLK // 2
    lo2 = tl.reshape(_lo(red), [G, 64])
    hi2 = tl.reshape(_hi(red), [G, 64])
    amax = tl.maximum(tl.max(tl.abs(lo2), axis=1), tl.max(tl.abs(hi2), axis=1))
    scale = amax / 448.0
    scale = tl.where(scale > 0, scale, 1.0)
    qlo = tl.clamp(lo2 / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    qhi = tl.clamp(hi2 / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    dq = _pack(qlo.to(tl.float32) * scale[:, None], qhi.to(tl.float32) * scale[:, None])
    # the owner writes the dequantized values: the same bits as the peers
    tl.store(res_out_ptr + gme, tl.reshape(dq, [BLK]), mask=active)
    b16 = (qlo.to(tl.int8, bitcast=True).to(tl.int32) & 0xFF) | (
        (qhi.to(tl.int8, bitcast=True).to(tl.int32) & 0xFF) << 8
    )  # [G, 64]
    a, b = tl.split(tl.reshape(b16, [G, 32, 2]))
    qword = tl.reshape(a | (b << 16), [QW])  # values 4j..4j+3 of the chunk
    return qword, scale


@triton.jit
def _fp8_byte(qv, shift, sc):
    return ((qv >> shift) & 0xFF).to(tl.int8).to(tl.float8e4nv, bitcast=True).to(
        tl.float32
    ) * sc


@triton.jit
def _gather_fp8(
    res_out_ptr,
    me,
    qdst,
    c,
    svec,
    nw,
    PART,
    g,
    pid,
    err_me,
    err_all,
    ticks,
    RANK: tl.constexpr,
    NGPU: tl.constexpr,
    SLOT: tl.constexpr,
    R2: tl.constexpr,
    BLK: tl.constexpr,
    SUB: tl.constexpr,
    QSLOT: tl.constexpr,
):
    """Send the scales, receive the payload and re-arm the FP8 inbox."""
    QW: tl.constexpr = BLK // 2
    G: tl.constexpr = BLK // 64
    SG: tl.constexpr = SUB * G
    QBUF: tl.constexpr = NGPU * QSLOT
    QD: tl.constexpr = SLOT // 2
    # Narrow scale tiles stalled on Triton 3.8. Repeat the indices for
    # polling and let only the first copy write or clear each scale.
    tl.static_assert(SG <= SCALE_TILE)
    sl = tl.arange(0, SCALE_TILE)
    sloc2 = g * 0 + (pid * SG + sl % SG)[None, :]
    copies = tl.broadcast_to(svec[None, :, :], [SCALE_TILE // SG, SUB, G])
    sval = g * 0 + tl.reshape(copies, [SCALE_TILE]).to(tl.int32, bitcast=True)[None, :]
    scale_chunk = (pid * SUB + (sl % SG) // G)[None, :]
    writers = (g != RANK) & (sl[None, :] < SG)
    smine = writers & (RANK * (PART // BLK) + scale_chunk < nw // BLK)
    tl.store(qdst + QD + sloc2, sval, mask=smine, cache_modifier=".wt")

    # Wait for the scales before receiving the FP8 payload.
    speer = (g != RANK) & (g * (PART // BLK) + scale_chunk < nw // BLK)
    sbase = me + R2 + c * QBUF + g * QSLOT + QD
    sv = tl.load(sbase + sloc2, cache_modifier=".cv")
    failed = pid * 0
    deadline = no_deadline(ticks)
    while (tl.sum(tl.sum(((sv == -1) & speer).to(tl.int32), axis=1), axis=0) > 0) & (
        failed == 0
    ):
        tl.debug_barrier()
        sv = tl.load(sbase + sloc2, cache_modifier=".cv")
        failed, deadline = wait_state(err_me, deadline, ticks)
    fail_record(err_all, RANK, pid, SITE_SCALES, failed)
    # All peers send their scales last. Poll the full payload in one tile.
    rx = tl.arange(0, SUB * QW)
    ox = tl.arange(0, SUB * BLK)
    ch = pid * SUB
    qloc = _hint(ch * QW + rx)[None, :]
    loc = _hint(ch * BLK + ox)[None, :]
    opos = g * PART + loc
    peer_chunks = nw // BLK - g * (PART // BLK) - ch
    qpeer = (g != RANK) & ((rx // QW)[None, :] < peer_chunks)
    qsrc = me + R2 + c * QBUF + g * QSLOT + qloc
    qv = tl.load(qsrc, cache_modifier=".cv")
    failed = pid * 0
    deadline = no_deadline(ticks)
    while (tl.sum(tl.sum(((qv == -1) & qpeer).to(tl.int32), axis=1), axis=0) > 0) & (
        failed == 0
    ):
        tl.debug_barrier()
        qv = tl.load(qsrc, cache_modifier=".cv")
        failed, deadline = wait_state(err_me, deadline, ticks)
    fail_record(err_all, RANK, pid, SITE_DATA, failed)
    # Keep the loop value live and reload the ready payload.
    qv = tl.where(qpeer, tl.load(qsrc, cache_modifier=".cv"), qv)
    sc = tl.load(sbase + (pid * SG + rx // 32)[None, :], cache_modifier=".cv").to(
        tl.float32, bitcast=True
    )
    lo = _pack(_fp8_byte(qv, 0, sc), _fp8_byte(qv, 8, sc))
    hi = _pack(_fp8_byte(qv, 16, sc), _fp8_byte(qv, 24, sc))
    out_mask = (g != RANK) & ((ox // BLK)[None, :] < peer_chunks)
    tl.store(res_out_ptr + opos, tl.interleave(lo, hi), mask=out_mask)

    # Re-arm both tiles in the previous round's buffer.
    r = (c + 2) % 3
    tl.store(
        me + R2 + r * QBUF + g * QSLOT + qloc,
        -1,
        mask=(g != RANK),
        cache_modifier=".wt",
    )
    tl.store(
        me + R2 + r * QBUF + g * QSLOT + QD + sloc2,
        tl.full([NGPU, SCALE_TILE], -1, tl.int32),
        mask=writers,
        cache_modifier=".wt",
    )


_ar_ws2_kernel_repr = make_kernel_repr(
    "_ar_ws2_kernel", ["NGPU", "BLK", "HAS_RES", "FP8_GATHER", "SUB"]
)


@triton.jit(repr=_ar_ws2_kernel_repr)
def _ar_ws2_kernel(
    x_ptr,
    res_ptr,
    res_out_ptr,
    cnt_ptr,
    nw,
    part,
    ticks,
    B0,
    B1,
    B2,
    B3,
    B4,
    B5,
    B6,
    B7,
    RANK: tl.constexpr,
    NGPU: tl.constexpr,
    SLOT: tl.constexpr,
    BLK: tl.constexpr,
    HAS_RES: tl.constexpr,
    BASE: tl.constexpr,
    FP8_GATHER: tl.constexpr,
    SUB: tl.constexpr,
):
    # Each wave handles one GPU. FP8 groups SUB complete chunks per program.
    pid = tl.program_id(0)
    g = tl.arange(0, NGPU)[:, None]
    c = tl.load(cnt_ptr + pid)
    PART = tl.multiple_of(part, SUB * BLK)
    BUF: tl.constexpr = NGPU * SLOT
    R2: tl.constexpr = BASE + 3 * BUF
    addrs = _bases_vec(B0, B1, B2, B3, B4, B5, B6, B7, NGPU)
    bases = addrs[:, None]
    addr = _pick(B0, B1, B2, B3, B4, B5, B6, B7, RANK)
    me = _aptr(addr)
    dst1 = tl.multiple_of(
        (bases + (BASE + c * BUF + RANK * SLOT) * 4).to(tl.pointer_type(tl.int32)),
        [16, 1],
    )
    # Push all chunks before polling. Exact mode also supports partial chunks.
    for i in tl.static_range(SUB):
        start = (pid * SUB + i) * BLK
        offsets = g * 0 + _hint(start + tl.arange(0, BLK))[None, :]
        pos = g * PART + offsets
        if FP8_GATHER:
            send = (g != RANK) & (g * PART + start < nw)
        else:
            send = (g != RANK) & (offsets < PART) & (pos < nw)
        xv = tl.load(x_ptr + pos, mask=send, other=0)
        tl.store(dst1 + offsets, _canon(xv), mask=send, cache_modifier=".wt")

    if FP8_GATHER:
        G: tl.constexpr = BLK // 64
        QW: tl.constexpr = BLK // 2
        QSLOT: tl.constexpr = SLOT // 2 + SLOT // 64
        QBUF: tl.constexpr = NGPU * QSLOT
        err_me = (addr - ERROR_BYTES).to(tl.pointer_type(tl.int32))
        err_all = addrs - ERROR_BYTES
        svec = tl.zeros([SUB, G], dtype=tl.float32)
        srow = tl.arange(0, SUB)[:, None]
        qdst = tl.multiple_of(
            (bases + (R2 + c * QBUF + RANK * QSLOT) * 4).to(tl.pointer_type(tl.int32)),
            [16, 1],
        )

    for s in tl.range(SUB, loop_unroll_factor=1):
        ch = pid * SUB + s
        loc = _hint(ch * BLK + tl.arange(0, BLK))
        loc2 = g * 0 + loc[None, :]
        gme = _hint(RANK * PART + loc)
        if FP8_GATHER:
            active = RANK * PART + ch * BLK < nw
            mine = (g != RANK) & active
            own = (g == RANK) & active
        else:
            active = (loc < PART) & (gme < nw)
            mine = (g != RANK) & active[None, :]
            own = (g == RANK) & active[None, :]
        src1 = me + BASE + c * BUF + g * SLOT + loc2
        w = tl.load(src1, cache_modifier=".cv")
        failed = pid * 0
        if FP8_GATHER:
            deadline = no_deadline(ticks)
        while (
            tl.sum(tl.sum((_sentinel(w) & mine).to(tl.int32), axis=1), axis=0) > 0
        ) & (failed == 0):
            tl.debug_barrier()
            w = tl.load(src1, cache_modifier=".cv")
            if FP8_GATHER:
                failed, deadline = wait_state(err_me, deadline, ticks)
        if FP8_GATHER:
            fail_record(err_all, RANK, pid, SITE_REDUCE_SCATTER, failed)
            w = tl.where(mine, w, 0)
        xme = tl.load(x_ptr + (g * 0 + gme[None, :]), mask=own, other=0)
        w = tl.where(g == RANK, xme, w)
        lo = tl.sum(_lo(w), axis=0)
        hi = tl.sum(_hi(w), axis=0)
        if HAS_RES:
            rw = tl.load(res_ptr + gme, mask=active, other=0)
            lo += _lo(rw)
            hi += _hi(rw)
        red = _pack(lo, hi)
        if FP8_GATHER:
            qword, scale = _pack_fp8_chunk(red, res_out_ptr, gme, active, BLK)
            svec = tl.where(srow == s, scale[None, :], svec)
            qloc2 = g * 0 + _hint(ch * QW + tl.arange(0, QW))[None, :]
            tl.store(
                qdst + qloc2, g * 0 + qword[None, :], mask=mine, cache_modifier=".wt"
            )
        else:
            tl.store(res_out_ptr + gme, red, mask=active)
            # phase 2 push: my reduced chunk to every GPU
            red2 = g * 0 + _canon(red)[None, :]
            dst2 = tl.multiple_of(
                (bases + (R2 + c * BUF + RANK * SLOT) * 4).to(
                    tl.pointer_type(tl.int32)
                ),
                [16, 1],
            )
            tl.store(dst2 + loc2, red2, mask=mine, cache_modifier=".wt")
            # receive: row g = GPU g's reduced chunk of part g
            src2 = me + R2 + c * BUF + g * SLOT + loc2
            v = tl.load(src2, cache_modifier=".cv")
            while (
                tl.sum(tl.sum((_sentinel(v) & send).to(tl.int32), axis=1), axis=0) > 0
            ):
                tl.debug_barrier()
                v = tl.load(src2, cache_modifier=".cv")
            tl.store(res_out_ptr + pos, v, mask=send)

    r = (c + 2) % 3
    if FP8_GATHER:
        _gather_fp8(
            res_out_ptr,
            me,
            qdst,
            c,
            svec,
            nw,
            PART,
            g,
            pid,
            err_me,
            err_all,
            ticks,
            RANK,
            NGPU,
            SLOT,
            R2,
            BLK,
            SUB,
            QSLOT,
        )
    else:
        tl.store(
            me + R2 + r * BUF + g * SLOT + offsets,
            -1,
            mask=g != RANK,
            cache_modifier=".wt",
        )
    # Re-arm the previous phase-1 buffer before advancing this program's round.
    clear = _hint(pid * SUB * BLK + tl.arange(0, SUB * BLK))[None, :]
    tl.store(
        me + BASE + r * BUF + g * SLOT + clear, -1, mask=g != RANK, cache_modifier=".wt"
    )
    tl.debug_barrier()
    tl.store(cnt_ptr + pid, (c + 1) % 3)


# repr: the config constants (not RANK / SLOT / BASE: per rank or per size)
_norm_kernel_repr = make_kernel_repr("_norm_kernel", ["W", "QUANT"])


@triton.jit(repr=_norm_kernel_repr)
def _norm_kernel(
    v_ptr,
    w_ptr,
    out_ptr,
    scale_ptr,
    eps,
    W: tl.constexpr,
    QUANT: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    # One row: v = residual_out (bf16 pairs as int32 words).
    row = tl.program_id(0)
    cols = _hint(tl.arange(0, W))
    offs = _hint(row * W + cols)
    v = tl.load(v_ptr + offs)
    f_lo = _lo(v)
    f_hi = _hi(v)
    rn = tl.rsqrt(tl.sum(f_lo * f_lo + f_hi * f_hi, axis=0) / (2 * W) + eps)
    ww = tl.load(w_ptr + cols)
    y_lo = f_lo * rn * _lo(ww)
    y_hi = f_hi * rn * _hi(ww)
    if QUANT:
        inv = 1.0 / tl.load(scale_ptr)
        q_lo = tl.minimum(tl.maximum(y_lo * inv, -FP8_MAX), FP8_MAX).to(tl.float8e4nv)
        q_hi = tl.minimum(tl.maximum(y_hi * inv, -FP8_MAX), FP8_MAX).to(tl.float8e4nv)
        b_lo = q_lo.to(tl.int8, bitcast=True).to(tl.int32) & 0xFF
        b_hi = q_hi.to(tl.int8, bitcast=True).to(tl.int32) & 0xFF
        tl.store(out_ptr + offs, ((b_hi << 8) | b_lo).to(tl.int16))
    else:
        tl.store(out_ptr + offs, _pack(y_lo, y_hi))
