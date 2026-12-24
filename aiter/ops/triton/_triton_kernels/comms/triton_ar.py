# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Triton kernels of TritonAllReduce (aiter/ops/triton/comms/triton_ar.py), gfx950.

Lamport all-reduce after aiter CAR: every rank pushes into the peers' uncached inboxes;
the data is the arrival signal (inboxes start as 0xFFFF, senders turn 0xFFFF halves
into 0x7FFF); 3 rotating buffers replace barriers; each program owns fixed inbox
positions and one round counter in device memory.
  _ar_one_shot: push the chunk to every peer, sum all ranks.
  _ar_two_shot: rank p reduces part p (reduce-scatter push), then pushes the result
                to every peer (all-gather push).
  _ar_two_shot_fp8: the two-shot with the all-gather in e4m3fn, one fp32 scale (amax /
                448) per 128 values (aiter CAR's open_fp8_quant scheme).
Wave split: a [NGPU, BLK] tile with num_warps = NGPU, so wave g handles GPU g. Rows are
GPU ids, not rotated, so all ranks add in the same order and get the same bits.

Every poll is bounded: it stops at the time limit (ticks, 100 MHz) or when the rank's
error record is set, and a timed-out poll writes [1, rank, program, site] into the
error record of every rank. Sites: 1 one-shot, 2 / 3 two-shot reduce-scatter /
all-gather, 4 / 5 / 6 fp8 reduce-scatter / all-gather data / all-gather scales.

Rules found the hard way on gfx950: polls are ".cv" loads and pushes / re-arms ".wt"
stores (else a poll can read a stale cached line); poll loads are unmasked, the mask
only enters the exit test (a tail mask miscompiled to irreducible control flow); a
barrier per poll iteration (the waves share the reduction scratch); one tile size per
mode (round counters and inbox positions depend on it); the fp8 decode re-reads the
inbox after its polls and does not reshape polled data; Triton's AMD buffer-ops pass is
off for these kernels (see comms/triton_ar.py).
"""

import triton
import triton.language as tl

from aiter.ops.triton._triton_kernels.common.comms_gfx950 import (
    ERROR_BYTES,
    bf_hi,
    bf_lo,
    canon,
    fail_record,
    no_deadline,
    pack_bf16,
    wait_state,
)
from aiter.ops.triton.utils._triton.kernel_repr import make_kernel_repr

SLOT_ALIGN = 512  # inbox slots are a multiple of every tile size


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
def _bases_vec(B0, B1, B2, B3, B4, B5, B6, B7, NGPU: tl.constexpr):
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
def _lo(w, BF16: tl.constexpr):
    if BF16:
        r = bf_lo(w)
    else:
        r = (w & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    return r


@triton.jit
def _hi(w, BF16: tl.constexpr):
    if BF16:
        r = bf_hi(w)
    else:
        r = (w >> 16).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    return r


@triton.jit
def _pack(f_lo, f_hi, BF16: tl.constexpr):
    if BF16:
        r = pack_bf16(f_lo, f_hi)
    else:
        a = f_lo.to(tl.float16).to(tl.int16, bitcast=True)
        b = f_hi.to(tl.float16).to(tl.int16, bitcast=True)
        r = (b.to(tl.int32) << 16) | (a.to(tl.int32) & 0xFFFF)
    return r


_ar_one_shot_repr = make_kernel_repr("_ar_one_shot", ["NGPU", "BLK", "BF16"])


@triton.jit(repr=_ar_one_shot_repr)
def _ar_one_shot(
    x_ptr,
    out_ptr,
    cnt_ptr,
    nw,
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
    BF16: tl.constexpr,
):
    pid = tl.program_id(0)
    g = tl.arange(0, NGPU)[:, None]
    loc = _hint(pid * BLK + tl.arange(0, BLK))
    loc2 = g * 0 + loc[None, :]
    m = loc < nw
    peer = (g != RANK) & (loc2 < nw)
    c = tl.load(cnt_ptr + pid)
    BUF: tl.constexpr = NGPU * SLOT
    bases = _bases_vec(B0, B1, B2, B3, B4, B5, B6, B7, NGPU)[:, None]
    me = _aptr(_pick(B0, B1, B2, B3, B4, B5, B6, B7, RANK))
    # error records: the start of each rank's IPC buffer, ERROR_BYTES before its inbox
    err_me = (_pick(B0, B1, B2, B3, B4, B5, B6, B7, RANK) - ERROR_BYTES).to(
        tl.pointer_type(tl.int32)
    )
    err_all = _bases_vec(B0, B1, B2, B3, B4, B5, B6, B7, NGPU) - ERROR_BYTES

    xw = tl.load(x_ptr + loc, mask=m, other=0)
    x2 = g * 0 + xw[None, :]
    dst = tl.multiple_of(
        (bases + (c * BUF + RANK * SLOT) * 4).to(tl.pointer_type(tl.int32)), [16, 1]
    )
    tl.store(dst + loc2, canon(x2), mask=peer, cache_modifier=".wt")
    src = me + c * BUF + g * SLOT + loc2
    w = tl.load(src, cache_modifier=".cv")
    failed = pid * 0
    deadline = no_deadline(ticks)
    while (tl.sum(tl.sum((_sentinel(w) & peer).to(tl.int32), axis=1), axis=0) > 0) & (
        failed == 0
    ):
        tl.debug_barrier()  # the next test reuses the reduction scratch
        w = tl.load(src, cache_modifier=".cv")
        failed, deadline = wait_state(err_me, deadline, ticks)
    fail_record(err_all, RANK, pid, 1, failed)
    w = tl.where(g == RANK, x2, w)
    lo = tl.sum(_lo(w, BF16), axis=0)
    hi = tl.sum(_hi(w, BF16), axis=0)
    tl.store(out_ptr + loc, _pack(lo, hi, BF16), mask=m)
    full = tl.full([NGPU, BLK], -1, tl.int32)
    tl.store(
        me + ((c + 2) % 3) * BUF + g * SLOT + loc2,
        full,
        mask=(g != RANK),
        cache_modifier=".wt",
    )
    tl.debug_barrier()
    tl.store(cnt_ptr + pid, (c + 1) % 3)


_ar_two_shot_repr = make_kernel_repr("_ar_two_shot", ["NGPU", "BLK", "BF16"])


@triton.jit(repr=_ar_two_shot_repr)
def _ar_two_shot(
    x_ptr,
    out_ptr,
    cnt_ptr,
    nw,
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
    BF16: tl.constexpr,
    BASE: tl.constexpr,
):
    pid = tl.program_id(0)
    g = tl.arange(0, NGPU)[:, None]
    loc = _hint(pid * BLK + tl.arange(0, BLK))
    loc2 = g * 0 + loc[None, :]
    c = tl.load(cnt_ptr + pid)
    BUF: tl.constexpr = NGPU * SLOT
    REGION: tl.constexpr = 3 * BUF
    R1: tl.constexpr = BASE
    R2: tl.constexpr = BASE + REGION
    PART = (nw + NGPU - 1) // NGPU
    PART = tl.multiple_of((PART + BLK - 1) // BLK * BLK, BLK)
    bases = _bases_vec(B0, B1, B2, B3, B4, B5, B6, B7, NGPU)[:, None]
    me = _aptr(_pick(B0, B1, B2, B3, B4, B5, B6, B7, RANK))
    # error records: the start of each rank's IPC buffer, ERROR_BYTES before its inbox
    err_me = (_pick(B0, B1, B2, B3, B4, B5, B6, B7, RANK) - ERROR_BYTES).to(
        tl.pointer_type(tl.int32)
    )
    err_all = _bases_vec(B0, B1, B2, B3, B4, B5, B6, B7, NGPU) - ERROR_BYTES

    gpos2 = g * PART + loc2
    peer = (g != RANK) & (loc2 < PART) & (gpos2 < nw)
    xv = tl.load(x_ptr + gpos2, mask=peer, other=0)
    dst1 = tl.multiple_of(
        (bases + (R1 + c * BUF + RANK * SLOT) * 4).to(tl.pointer_type(tl.int32)),
        [16, 1],
    )
    tl.store(dst1 + loc2, canon(xv), mask=peer, cache_modifier=".wt")
    gme = _hint(RANK * PART + loc)
    mm = (loc < PART) & (gme < nw)
    mm2 = mm[None, :] & (g >= 0)
    mine = (g != RANK) & mm2
    src1 = me + R1 + c * BUF + g * SLOT + loc2
    w = tl.load(src1, cache_modifier=".cv")
    failed = pid * 0
    deadline = no_deadline(ticks)
    while (tl.sum(tl.sum((_sentinel(w) & mine).to(tl.int32), axis=1), axis=0) > 0) & (
        failed == 0
    ):
        tl.debug_barrier()  # the next test reuses the reduction scratch
        w = tl.load(src1, cache_modifier=".cv")
        failed, deadline = wait_state(err_me, deadline, ticks)
    fail_record(err_all, RANK, pid, 2, failed)
    xme = tl.load(x_ptr + (g * 0 + gme[None, :]), mask=(g == RANK) & mm2, other=0)
    w = tl.where(g == RANK, xme, w)
    red = _pack(tl.sum(_lo(w, BF16), axis=0), tl.sum(_hi(w, BF16), axis=0), BF16)
    tl.store(out_ptr + gme, red, mask=mm)
    red2 = g * 0 + canon(red)[None, :]
    dst2 = tl.multiple_of(
        (bases + (R2 + c * BUF + RANK * SLOT) * 4).to(tl.pointer_type(tl.int32)),
        [16, 1],
    )
    tl.store(dst2 + loc2, red2, mask=mine, cache_modifier=".wt")
    src2 = me + R2 + c * BUF + g * SLOT + loc2
    v = tl.load(src2, cache_modifier=".cv")
    failed = pid * 0
    deadline = no_deadline(ticks)
    while (tl.sum(tl.sum((_sentinel(v) & peer).to(tl.int32), axis=1), axis=0) > 0) & (
        failed == 0
    ):
        tl.debug_barrier()  # the next test reuses the reduction scratch
        v = tl.load(src2, cache_modifier=".cv")
        failed, deadline = wait_state(err_me, deadline, ticks)
    fail_record(err_all, RANK, pid, 3, failed)
    tl.store(out_ptr + gpos2, v, mask=peer)
    r = (c + 2) % 3
    full = tl.full([NGPU, BLK], -1, tl.int32)
    tl.store(
        me + R1 + r * BUF + g * SLOT + loc2,
        full,
        mask=(g != RANK),
        cache_modifier=".wt",
    )
    tl.store(
        me + R2 + r * BUF + g * SLOT + loc2,
        full,
        mask=(g != RANK),
        cache_modifier=".wt",
    )
    tl.debug_barrier()
    tl.store(cnt_ptr + pid, (c + 1) % 3)


_ar_two_shot_fp8_repr = make_kernel_repr("_ar_two_shot_fp8", ["NGPU", "BF16"])


@triton.jit(repr=_ar_two_shot_fp8_repr)
def _ar_two_shot_fp8(
    x_ptr,
    out_ptr,
    cnt_ptr,
    nw,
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
    BF16: tl.constexpr,
    BASE: tl.constexpr,
    QBASE: tl.constexpr,
):
    """Two-shot with an fp8 all-gather (aiter CAR's open_fp8_quant scheme):
    phase 1 pushes full precision; phase 2 pushes the reduced part as e4m3fn
    with one fp32 scale (amax / 448) per 128 values -- one 64-word tile. The
    owner writes the dequantized values too, so all ranks get the same bits.
    No canonicalisation: 0xFF is NaN in e4m3fn and the scale is never NaN,
    so a word of 4 values or a scale can never be the sentinel 0xFFFFFFFF."""
    BLK: tl.constexpr = 64
    QW: tl.constexpr = 32
    pid = tl.program_id(0)
    g = tl.arange(0, NGPU)[:, None]
    loc = _hint(pid * BLK + tl.arange(0, BLK))
    loc2 = g * 0 + loc[None, :]
    c = tl.load(cnt_ptr + pid)
    BUF: tl.constexpr = NGPU * SLOT
    QBUF: tl.constexpr = NGPU * QSLOT
    QD: tl.constexpr = SLOT // 2  # fp8 data words per GPU; scales follow
    PART = (nw + NGPU - 1) // NGPU
    PART = tl.multiple_of((PART + BLK - 1) // BLK * BLK, BLK)
    bases = _bases_vec(B0, B1, B2, B3, B4, B5, B6, B7, NGPU)[:, None]
    me = _aptr(_pick(B0, B1, B2, B3, B4, B5, B6, B7, RANK))
    # error records: the start of each rank's IPC buffer, ERROR_BYTES before its inbox
    err_me = (_pick(B0, B1, B2, B3, B4, B5, B6, B7, RANK) - ERROR_BYTES).to(
        tl.pointer_type(tl.int32)
    )
    err_all = _bases_vec(B0, B1, B2, B3, B4, B5, B6, B7, NGPU) - ERROR_BYTES

    # phase 1: reduce-scatter, full precision (as _ar_two_shot)
    gpos2 = g * PART + loc2
    peer = (g != RANK) & (gpos2 < nw)
    xv = tl.load(x_ptr + gpos2, mask=peer, other=0)
    dst1 = tl.multiple_of(
        (bases + (BASE + c * BUF + RANK * SLOT) * 4).to(tl.pointer_type(tl.int32)),
        [16, 1],
    )
    tl.store(dst1 + loc2, canon(xv), mask=peer, cache_modifier=".wt")
    gme = _hint(RANK * PART + loc)
    mm = gme < nw
    mm2 = mm[None, :] & (g >= 0)
    mine = (g != RANK) & mm2
    src1 = me + BASE + c * BUF + g * SLOT + loc2
    w = tl.load(src1, cache_modifier=".cv")
    failed = pid * 0
    deadline = no_deadline(ticks)
    while (tl.sum(tl.sum((_sentinel(w) & mine).to(tl.int32), axis=1), axis=0) > 0) & (
        failed == 0
    ):
        tl.debug_barrier()  # the next test reuses the reduction scratch
        w = tl.load(src1, cache_modifier=".cv")
        failed, deadline = wait_state(err_me, deadline, ticks)
    fail_record(err_all, RANK, pid, 4, failed)
    xme = tl.load(x_ptr + (g * 0 + gme[None, :]), mask=(g == RANK) & mm2, other=0)
    w = tl.where(g == RANK, xme, tl.where(mine, w, 0))
    red = _pack(tl.sum(_lo(w, BF16), axis=0), tl.sum(_hi(w, BF16), axis=0), BF16)
    lo = _lo(red, BF16)
    hi = _hi(red, BF16)  # rounded to the output dtype first, as aiter
    amax = tl.maximum(tl.max(tl.abs(lo), axis=0), tl.max(tl.abs(hi), axis=0))
    scale = amax / 448.0
    scale = tl.where(scale > 0, scale, 1.0)
    qlo = tl.clamp(lo / scale, -448.0, 448.0).to(tl.float8e4nv)
    qhi = tl.clamp(hi / scale, -448.0, 448.0).to(tl.float8e4nv)
    blo = qlo.to(tl.int8, bitcast=True).to(tl.int32) & 0xFF
    bhi = qhi.to(tl.int8, bitcast=True).to(tl.int32) & 0xFF
    dq = _pack(qlo.to(tl.float32) * scale, qhi.to(tl.float32) * scale, BF16)
    tl.store(out_ptr + gme, dq, mask=mm)
    a, b = tl.split(tl.reshape(blo | (bhi << 8), [QW, 2]))
    qword = a | (b << 16)

    # phase 2: all-gather in fp8
    j = tl.arange(0, QW)
    qloc2 = g * 0 + (pid * QW + j)[None, :]
    qmine = (g != RANK) & ((RANK * PART + pid * BLK + 2 * j)[None, :] < nw)
    dq2 = tl.multiple_of(
        (bases + (QBASE + c * QBUF + RANK * QSLOT) * 4).to(tl.pointer_type(tl.int32)),
        [16, 1],
    )
    tl.store(dq2 + qloc2, g * 0 + qword[None, :], mask=qmine, cache_modifier=".wt")
    # the scale word: lane j == 0 of row g (1-D [NGPU] vectors deadlocked)
    zq = qloc2 * 0
    sdst = (bases + (QBASE + c * QBUF + RANK * QSLOT + QD + pid) * 4).to(
        tl.pointer_type(tl.int32)
    )
    tl.store(
        sdst + zq,
        zq + scale.to(tl.int32, bitcast=True),
        mask=(g != RANK) & (j[None, :] == 0) & (RANK * PART + pid * BLK < nw),
        cache_modifier=".wt",
    )

    qsrc = me + QBASE + c * QBUF + g * QSLOT + qloc2
    ssrc = me + QBASE + c * QBUF + g * QSLOT + QD + pid + zq
    qpeer = (g != RANK) & ((g * PART + pid * BLK + 2 * j[None, :]) < nw)
    speer = (g != RANK) & (g * PART + pid * BLK < nw) & (j[None, :] >= 0)
    qv = tl.load(qsrc, cache_modifier=".cv")
    failed = pid * 0
    deadline = no_deadline(ticks)
    while (tl.sum(tl.sum(((qv == -1) & qpeer).to(tl.int32), axis=1), axis=0) > 0) & (
        failed == 0
    ):
        tl.debug_barrier()  # the next test reuses the reduction scratch
        qv = tl.load(qsrc, cache_modifier=".cv")
        failed, deadline = wait_state(err_me, deadline, ticks)
    fail_record(err_all, RANK, pid, 5, failed)
    # the scale in a loop of its own: a combined exit test let the scale
    # through as the sentinel (NaN tiles, 2026-11-16)
    sv = tl.load(ssrc, cache_modifier=".cv")
    failed = pid * 0
    deadline = no_deadline(ticks)
    while (tl.sum(tl.sum(((sv == -1) & speer).to(tl.int32), axis=1), axis=0) > 0) & (
        failed == 0
    ):
        tl.debug_barrier()  # the next test reuses the reduction scratch
        sv = tl.load(ssrc, cache_modifier=".cv")
        failed, deadline = wait_state(err_me, deadline, ticks)
    fail_record(err_all, RANK, pid, 6, failed)
    # load once more after the polls: the values carried out of the loops
    # were stale -- whole NaN tiles although the loops had seen the data and
    # the scale arrive (the decode after the loop reshapes them; 2026-11-16)
    qv = tl.load(qsrc, cache_modifier=".cv")
    sv = tl.load(ssrc, cache_modifier=".cv")
    # Decode without reshaping polled data: bytes 0-1 of fp8 word j are out
    # word 2j, bytes 2-3 word 2j+1 (two strided stores). The join/reshape
    # decode gave wrong values at 2 GPUs, where the [2, 32] tile has fewer
    # elements than threads (2026-11-30).
    sc = sv.to(tl.float32, bitcast=True)
    f0 = (qv & 0xFF).to(tl.int8).to(tl.float8e4nv, bitcast=True).to(tl.float32) * sc
    f1 = ((qv >> 8) & 0xFF).to(tl.int8).to(tl.float8e4nv, bitcast=True).to(
        tl.float32
    ) * sc
    f2 = ((qv >> 16) & 0xFF).to(tl.int8).to(tl.float8e4nv, bitcast=True).to(
        tl.float32
    ) * sc
    f3 = ((qv >> 24) & 0xFF).to(tl.int8).to(tl.float8e4nv, bitcast=True).to(
        tl.float32
    ) * sc
    opos = g * PART + pid * BLK + 2 * j[None, :]
    tl.store(out_ptr + opos, _pack(f0, f1, BF16), mask=qpeer)
    tl.store(
        out_ptr + opos + 1, _pack(f2, f3, BF16), mask=(g != RANK) & (opos + 1 < nw)
    )

    r = (c + 2) % 3
    tl.store(
        me + BASE + r * BUF + g * SLOT + loc2,
        tl.full([NGPU, BLK], -1, tl.int32),
        mask=(g != RANK),
        cache_modifier=".wt",
    )
    tl.store(
        me + QBASE + r * QBUF + g * QSLOT + qloc2,
        tl.full([NGPU, QW], -1, tl.int32),
        mask=(g != RANK),
        cache_modifier=".wt",
    )
    tl.store(
        me + QBASE + r * QBUF + g * QSLOT + QD + pid + zq,
        tl.full([NGPU, QW], -1, tl.int32),
        mask=(g != RANK) & (j[None, :] == 0),
        cache_modifier=".wt",
    )
    tl.debug_barrier()
    tl.store(cnt_ptr + pid, (c + 1) % 3)
