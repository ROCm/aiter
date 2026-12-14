# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Triton kernel of the compressed two-shot all-reduce + residual add
(aiter/ops/triton/comms/fused/all_reduce_add_rmsnorm_compressed.py): plain
Triton, gfx950. The RMSNorm that follows is _norm_kernel of
all_reduce_add_rmsnorm.py, unchanged.

_ar_ws2q_kernel is _ar_ws2_kernel with phase 2 (the all-gather of the reduced
parts) sent as fp8 e4m3fn, one fp32 scale (amax / 448) per 128 values: the
open_fp8_quant scheme of aiter's custom all-reduce. Phase 1 stays bf16: each
part is summed exactly in fp32, rounded once to bf16, then quantized once. The
owner writes the dequantized values too, so all ranks get the same bits.

One program = SUB chunks of 256 words (512 values, 4 scale groups each):
  phase 1  [NGPU, 256-word] tile, wave g = GPU g, as _ar_ws2_kernel.
  quantize my reduced chunk: [4, 64-word] groups -> 128 fp8 words.
  phase 2  [NGPU, 256-word] tiles poll two chunks at a time. The
           program's SUB * 4 scales go to each peer as one 128-byte line
           (SUB = 8). One 16-byte scale write per chunk was a partial-line
           remote write: ~46 us of 265 at 2048 rows (2026-11-19).
Received words are re-read after their poll (loop-carried values were stale
in triton_ar's fp8 kernel) and decoded into adjacent bf16 words. SUB must be 8:
2 and 4 deadlocked (an [NGPU, SUB * 4] scale tile has fewer elements than
threads), 16 crashed the Triton 3.8 compiler.

Every poll is bounded, as in triton_ar: it stops at the time limit (ticks,
100 MHz) or when this rank's error record is set, and a poll that timed out
writes [1, rank, program, site] into the record of every rank.

Inbox of each rank (its own IPC buffer, after the error record), int32 words:
phase 1 [3][NGPU][SLOT], then phase 2 [3][NGPU][QSLOT], QSLOT = SLOT / 2 fp8
data words + SLOT / 64 scales.
"""

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.common.comms_gfx950 import (
    ERROR_BYTES,
    fail_record,
    no_deadline,
    wait_state,
)
from aiter.ops.triton._triton_kernels.comms.fused.all_reduce_add_rmsnorm import (
    _aptr,
    _bases_vec,
    _canon,
    _hi,
    _hint,
    _lo,
    _pack,
    _pick,
    _sentinel,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

QBLK = 256  # words per chunk (phase 1)
SUB = 8  # chunks per program
# poll sites of the error record
SITE_REDUCE_SCATTER: tl.constexpr = tl.constexpr(1)
SITE_SCALES: tl.constexpr = tl.constexpr(2)
SITE_DATA: tl.constexpr = tl.constexpr(3)


@triton.jit
def _p1_push(x_ptr, dst1, nw, PART, ch, g, RANK: tl.constexpr, BLK: tl.constexpr):
    """phase 1, chunk ch: push chunk ch of part g to GPU g"""
    loc2 = g * 0 + _hint(ch * BLK + tl.arange(0, BLK))[None, :]
    gpos2 = g * PART + loc2
    peer = (g != RANK) & (g * PART + ch * BLK < nw)
    xv = tl.load(x_ptr + gpos2, mask=peer, other=0)
    tl.store(dst1 + loc2, _canon(xv), mask=peer, cache_modifier=".wt")


@triton.jit
def _p1_reduce(
    x_ptr,
    res_ptr,
    res_out_ptr,
    src1b,
    nw,
    PART,
    ch,
    g,
    err_me,
    err_all,
    ticks,
    pid,
    RANK: tl.constexpr,
    SLOT: tl.constexpr,
    BLK: tl.constexpr,
    HAS_RES: tl.constexpr,
):
    """phase 1, chunk ch: wait for the peers' chunks of my part, sum them in
    fp32 with mine and the residual, quantize per 128 values. Writes the
    owner's dequantized residual_out; returns the fp8 words and 4 scales."""
    G: tl.constexpr = BLK // 64
    QW: tl.constexpr = BLK // 2
    loc = _hint(ch * BLK + tl.arange(0, BLK))
    loc2 = g * 0 + loc[None, :]
    gme = _hint(RANK * PART + loc)
    active = RANK * PART + ch * BLK < nw
    mine = (g != RANK) & active
    src1 = src1b + g * SLOT + loc2
    w = tl.load(src1, cache_modifier=".cv")
    failed = pid * 0
    deadline = no_deadline(ticks)
    while (tl.sum(tl.sum((_sentinel(w) & mine).to(tl.int32), axis=1), axis=0) > 0) & (
        failed == 0
    ):
        tl.debug_barrier()
        w = tl.load(src1, cache_modifier=".cv")
        failed, deadline = wait_state(err_me, deadline, ticks)
    fail_record(err_all, RANK, pid, SITE_REDUCE_SCATTER, failed)
    xme = tl.load(x_ptr + (g * 0 + gme[None, :]), mask=(g == RANK) & active, other=0)
    w = tl.where(g == RANK, xme, tl.where(mine, w, 0))
    lo = tl.sum(_lo(w), axis=0)
    hi = tl.sum(_hi(w), axis=0)
    if HAS_RES:
        rw = tl.load(res_ptr + gme, mask=active, other=0)
        lo += _lo(rw)
        hi += _hi(rw)
    red = _pack(lo, hi)  # bf16 sum, rounded once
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


# repr: the config constants (not RANK / SLOT / QSLOT: per rank or per size)
_ar_ws2q_kernel_repr = make_kernel_repr("_ar_ws2q_kernel", ["NGPU", "SUB", "HAS_RES"])


@triton.jit(repr=_ar_ws2q_kernel_repr)
def _ar_ws2q_kernel(
    x_ptr,
    res_ptr,
    res_out_ptr,
    cnt_ptr,
    nw,
    PART,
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
    QSLOT: tl.constexpr,
    HAS_RES: tl.constexpr,
    SUB: tl.constexpr,
):
    BLK: tl.constexpr = 256
    QW: tl.constexpr = 128
    G: tl.constexpr = 4
    SG: tl.constexpr = SUB * G
    pid = tl.program_id(0)
    g = tl.arange(0, NGPU)[:, None]
    c = tl.load(cnt_ptr + pid)
    PART = tl.multiple_of(PART, SUB * BLK)
    BUF: tl.constexpr = NGPU * SLOT
    QBUF: tl.constexpr = NGPU * QSLOT
    R2: tl.constexpr = 3 * BUF
    QD: tl.constexpr = SLOT // 2
    bases = _bases_vec(B0, B1, B2, B3, B4, B5, B6, B7, NGPU)[:, None]
    me = _aptr(_pick(B0, B1, B2, B3, B4, B5, B6, B7, RANK))
    # error records: the start of each rank's IPC buffer, ERROR_BYTES before its inbox
    err_me = (_pick(B0, B1, B2, B3, B4, B5, B6, B7, RANK) - ERROR_BYTES).to(
        tl.pointer_type(tl.int32)
    )
    err_all = _bases_vec(B0, B1, B2, B3, B4, B5, B6, B7, NGPU) - ERROR_BYTES
    dst1 = tl.multiple_of(
        (bases + (c * BUF + RANK * SLOT) * 4).to(tl.pointer_type(tl.int32)), [16, 1]
    )
    qdst = tl.multiple_of(
        (bases + (R2 + c * QBUF + RANK * QSLOT) * 4).to(tl.pointer_type(tl.int32)),
        [16, 1],
    )
    j = tl.arange(0, QW)

    # nw and PART are multiples of BLK, so each chunk is either full or inactive.
    # Push all phase-1 chunks before waiting for the first chunk.
    for s in tl.static_range(SUB):
        _p1_push(x_ptr, dst1, nw, PART, pid * SUB + s, g, RANK, BLK)
    svec = tl.zeros([SUB, G], dtype=tl.float32)
    srow = tl.arange(0, SUB)[:, None]
    for s in tl.range(SUB, loop_unroll_factor=1):
        ch = pid * SUB + s
        qword, scale = _p1_reduce(
            x_ptr,
            res_ptr,
            res_out_ptr,
            me + c * BUF,
            nw,
            PART,
            ch,
            g,
            err_me,
            err_all,
            ticks,
            pid,
            RANK,
            SLOT,
            BLK,
            HAS_RES,
        )
        svec = tl.where(srow == s, scale[None, :], svec)
        qloc2 = g * 0 + _hint(ch * QW + j)[None, :]
        qval = g * 0 + qword[None, :]
        tl.store(
            qdst + qloc2,
            qval,
            mask=(g != RANK) & (RANK * PART + ch * BLK < nw),
            cache_modifier=".wt",
        )
    # Send all scales of the program in one line per peer.
    sl = tl.arange(0, SG)
    sloc2 = g * 0 + (pid * SG + sl)[None, :]
    sval = g * 0 + tl.reshape(svec, [SG]).to(tl.int32, bitcast=True)[None, :]
    scale_chunk = (pid * SUB + sl // G)[None, :]
    smine = (g != RANK) & (RANK * (PART // BLK) + scale_chunk < nw // BLK)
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
    # Poll and decode several chunks together to amortize block-wide waits.
    RX_CHUNKS: tl.constexpr = 2
    rx = tl.arange(0, RX_CHUNKS * QW)
    ox = tl.arange(0, RX_CHUNKS * BLK)
    for s in tl.range(0, SUB, RX_CHUNKS, loop_unroll_factor=1):
        ch = pid * SUB + s
        qloc = _hint(ch * QW + rx)[None, :]
        opos = g * PART + _hint(ch * BLK + ox)[None, :]
        peer_chunks = nw // BLK - g * (PART // BLK) - ch
        qpeer = (g != RANK) & ((rx // QW)[None, :] < peer_chunks)
        qsrc = me + R2 + c * QBUF + g * QSLOT + qloc
        qv = tl.load(qsrc, cache_modifier=".cv")
        failed = pid * 0
        deadline = no_deadline(ticks)
        while (
            tl.sum(tl.sum(((qv == -1) & qpeer).to(tl.int32), axis=1), axis=0) > 0
        ) & (failed == 0):
            tl.debug_barrier()
            qv = tl.load(qsrc, cache_modifier=".cv")
            failed, deadline = wait_state(err_me, deadline, ticks)
        fail_record(err_all, RANK, pid, SITE_DATA, failed)
        # Keep the loop value live and reload the ready payload.
        qv = tl.where(qpeer, tl.load(qsrc, cache_modifier=".cv"), qv)
        sc = tl.load(
            sbase + (pid * SG + s * G + rx // 32)[None, :], cache_modifier=".cv"
        ).to(tl.float32, bitcast=True)
        lo = _pack(_fp8_byte(qv, 0, sc), _fp8_byte(qv, 8, sc))
        hi = _pack(_fp8_byte(qv, 16, sc), _fp8_byte(qv, 24, sc))
        out_mask = (g != RANK) & ((ox // BLK)[None, :] < peer_chunks)
        tl.store(res_out_ptr + opos, tl.interleave(lo, hi), mask=out_mask)

    # Re-arm both tiles in the previous round's buffer.
    r = (c + 2) % 3
    rloc = _hint(pid * SUB * BLK + tl.arange(0, SUB * BLK))
    qrloc = _hint(pid * SUB * QW + tl.arange(0, SUB * QW))
    tl.store(
        me + r * BUF + g * SLOT + rloc[None, :],
        -1,
        mask=(g != RANK),
        cache_modifier=".wt",
    )
    tl.store(
        me + R2 + r * QBUF + g * QSLOT + qrloc[None, :],
        -1,
        mask=(g != RANK),
        cache_modifier=".wt",
    )
    tl.store(
        me + R2 + r * QBUF + g * QSLOT + QD + sloc2,
        tl.full([NGPU, SG], -1, tl.int32),
        mask=(g != RANK),
        cache_modifier=".wt",
    )
    tl.debug_barrier()
    tl.store(cnt_ptr + pid, (c + 1) % 3)
