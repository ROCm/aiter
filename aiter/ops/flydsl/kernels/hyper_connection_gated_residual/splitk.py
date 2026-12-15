# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Split-K MFMA Gated Residual for decode-sized M on gfx942.

MI300's XCDs do not share L2, so the split-K partials are published through a
kernel boundary rather than a cross-workgroup counter:

1. ``_gr_splitk_down``: the merged down+inject GEMM over K chunks that stay
   inside one stream, run on ``r`` and ``y`` separately. ``r2 = r + g * y``
   with a per-row, per-stream gate ``g``, so ``r2 @ W = r @ W + g * (y @ W)``
   and the A operand needs no elementwise combine. Each 32-wide K window is
   combined once, by one column group, to write ``r2`` and its per-row
   sum-of-squares partial.
2. ``_gr_splitk_reduce``: per-stream ``rrms`` from the square partials, then
   ``dot = sum_s rrms_s * (sum of stream s partials)``; SiLU(dot / hc) for the
   low-rank columns and the raw dot for the inject columns.
3. ``_gr_splitk_up``: the low-rank up GEMM, sigmoid gate and stream mean of
   ``xn = bf16(r2 * rrms * (1 + w))``, re-formed from ``r2`` rather than stored.

While ``M * lowrank`` is small ``_gr_splitk_reduce_up`` does 2 and 3 in one
dispatch: every workgroup re-reduces the few partials itself.

``rrms`` and the gate scale the down dot after the GEMM, so ``r2`` and ``xn``
are not rounded to BF16 on the way into it: results match the float32 oracle
to BF16 accuracy, not bit-for-bit. The down weight must have ``(1 + w)``
folded in (:func:`~.op.fold_norm_weight`).

Weights are read in place or, faster, from MFMA-ordered copies made once by
:func:`pack_gr_decode_weights` (the layout of
:func:`aiter.ops.flydsl.hc_mix.pack_hc_weights`): each wave then loads 1 KB
contiguous per K window instead of sixteen 64-byte row segments.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, math, range_constexpr, rocdl
from flydsl.expr import math as fmath
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.mxfp4_gemm_common import lds_typed_ptr, lds_vec_load
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

# Rows per MFMA tile; the A operand is indexed by ``lane % 16`` whatever M is.
_TILE = 16
# Rows routed here: at 1 row the skinny path and above 64 the tiled path are as
# fast or faster on MI308X.
SPLITK_ROWS = (2, 64)
# Rows routed here given packed weights, which beat both paths up to 128 rows.
SPLITK_PACKED_ROWS = (1, 128)
# K elements per down wave: eight 32-wide windows, every load issued up front.
_WAVE_K = 256
# Column tiles per down wave.
_CPW = 2
# BF16 row pad of the LDS-staged low-rank operand; see hc_mix._LDS_ROW_PAD.
_LDS_ROW_PAD = 8
# Up-GEMM waves per workgroup, one 16-column output tile each.
_UP_WAVES = 4
# Largest M * lowrank the fused reduce + up re-reduces per workgroup.
_FUSE_ELEMS = 512


def _load(buf, offset, width, dtype):
    """Buffer load of ``width`` elements at ``offset``; OOB reads return zero."""
    if width == 8:
        kind = fx.rocdl.BufferCopy128b()
    elif dtype == fx.Float32:
        kind = fx.rocdl.BufferCopy32b()
    else:
        kind = fx.rocdl.BufferCopy16b()
    view = fx.make_view(fx.get_iter(buf) + fx.Int32(offset), fx.make_layout(width, 1))
    frag = fx.make_rmem_tensor(width, dtype)
    fx.copy(fx.make_copy_atom(kind, dtype), view, frag)
    return fx.Vector(frag.load())


def _store(buf, offset, value, dtype, width=1):
    """Buffer store; OOB stores are dropped."""
    if width == 8:
        kind = fx.rocdl.BufferCopy128b()
    elif dtype == fx.Float32:
        kind = fx.rocdl.BufferCopy32b()
    else:
        kind = fx.rocdl.BufferCopy16b()
    view = fx.make_view(fx.get_iter(buf) + fx.Int32(offset), fx.make_layout(width, 1))
    frag = fx.make_rmem_tensor(width, dtype)
    frag.store(fx.Vector.from_elements([value], dtype) if width == 1 else value)
    fx.copy(fx.make_copy_atom(kind, dtype), frag, view)


def _lds_f32(base, byte_offset):
    return lds_typed_ptr(base, fx.Float32.ir_type, align=4, byte_offset=byte_offset)


def _lds_load_f32(base, byte_offset):
    return fx.Float32(lds_vec_load(base, byte_offset, fx.Float32.ir_type, fx.Float32))


def _halves(v8):
    """Two i16x4 MFMA operands from eight BF16 values (K order kept per half)."""
    q = fx.Vector(v8).bitcast(fx.Int64)
    return [
        fx.Vector.from_elements([q[h]], dtype=fx.Int64).bitcast(fx.Int16)
        for h in range(2)
    ]


def _mfma32(a8, b8, acc):
    """A 32-wide K window as two 16x16x16 BF16 MFMAs.

    A and B load the same eight K values per lane, so splitting both the same
    way pairs every product; the two halves together cover the window.
    """
    ah, bh = _halves(a8), _halves(b8)
    for h in range(2):
        acc = fx.Vector(
            rocdl.mfma_f32_16x16x16bf16_1k(T.vec(4, T.f32), [ah[h], bh[h], acc])
        )
    return acc


def _sigmoid(x):
    return fx.Float32(1.0) / (fx.Float32(1.0) + math.exp(-x))


def _gate(inj, hc):
    """Combine gate ``2 * sigmoid(inj / hc)`` from a loaded BF16 injection."""
    return fx.Float32(2.0) * _sigmoid(inj[0].to(fx.Float32) * fx.Float32(1.0 / hc))


def _wave_sum(v):
    for sh in range(6):
        v = v + fx.Float32(gpu.shuffle(v, fx.Int32(32 >> sh), fx.Int32(64), mode="xor"))
    return v


def _stream_mean(value, hc):
    """Mean over ``hc`` adjacent lanes (the streams of one output channel)."""
    for b in range(hc.bit_length() - 1):
        value = value + fx.Float32(
            gpu.shuffle(value, fx.Int32(1 << b), fx.Int32(64), mode="xor")
        )
    return value * fx.Float32(1.0 / hc)


@functools.cache
def _lds_words(words):
    """LDS scratch of ``words`` i32 words, addressed by byte offset."""

    @fx.struct
    class Scratch:
        t: fx.Array[fx.Int32, words, 16]

    return Scratch


def _lds_base(words):
    lds = fx.SharedAllocator().allocate(_lds_words(words)).peek()
    return fx.Int32(fx.ptrtoint(lds.t.ptr))


@flyc.kernel
def _gr_splitk_down(
    RES: fx.Tensor,  # [M, K] bf16
    Y: fx.Tensor,  # [M, HS] bf16, read iff COMBINE
    INJ: fx.Tensor,  # [M, HC] bf16 with row stride INJ_STRIDE, read iff COMBINE
    W: fx.Tensor,  # [NP, K] bf16 (MFMA-packed iff PACKED), (1 + w) folded in
    R2: fx.Tensor,  # [M, K] bf16, written iff COMBINE
    P: fx.Tensor,  # [SPLIT, M, NP] f32
    SQ: fx.Tensor,  # [SPLIT, STEPS, M] f32, STEPS = K / SPLIT / 32
    M: fx.Constexpr[int],
    K: fx.Constexpr[int],
    HC: fx.Constexpr[int],
    NP: fx.Constexpr[int],
    SPLIT: fx.Constexpr[int],
    MG: fx.Constexpr[int],
    WAVES: fx.Constexpr[int],
    INJ_STRIDE: fx.Constexpr[int],
    COMBINE: fx.Constexpr[bool],
    PACKED: fx.Constexpr[bool],
):
    """Grid (NP / 32, SPLIT, m groups); WAVES waves split each K chunk."""
    tid = fx.Int32(gpu.thread_id("x"))
    lane = tid % 64
    wv = tid // 64
    nt = fx.Int32(gpu.block_id("x"))
    sp = fx.Int32(gpu.block_id("y"))
    mg = fx.Int32(gpu.block_id("z"))
    hs = K // HC
    chunk_steps = K // SPLIT // 32
    steps = chunk_steps // WAVES
    groups = NP // (_TILE * _CPW)
    s = sp // (SPLIT // HC)
    # This wave's first window within the chunk, and its first K element.
    w0 = wv * steps
    k0 = (sp * chunk_steps + w0) * 32
    kg = lane // 16 * 8
    res = fx.rocdl.make_buffer_tensor(RES, max_size=False)
    w = fx.rocdl.make_buffer_tensor(W, max_size=False)
    p = fx.rocdl.make_buffer_tensor(P, max_size=False)
    sq_out = fx.rocdl.make_buffer_tensor(SQ, max_size=False)
    if const_expr(COMBINE):
        y = fx.rocdl.make_buffer_tensor(Y, max_size=False)
        inj = fx.rocdl.make_buffer_tensor(INJ, max_size=False)
        r2 = fx.rocdl.make_buffer_tensor(R2, max_size=False)

    tiles = [nt * _CPW + c for c in range_constexpr(_CPW)]
    ns = [tiles[c] * _TILE + lane % 16 for c in range_constexpr(_CPW)]
    # A-operand rows (lane % 16) and output rows (4 per lane), per m tile.
    arows = [(mg * MG + t) * _TILE + lane % 16 for t in range_constexpr(MG)]
    a_in = [(arows[t] < M) for t in range_constexpr(MG)]
    crows = [
        [(mg * MG + t) * _TILE + lane // 16 * 4 + i for i in range_constexpr(4)]
        for t in range_constexpr(MG)
    ]

    # Every load is issued before any arithmetic, window by window, and the
    # scheduling barrier stops the scheduler from trading them for registers
    # (which serializes memory round trips). Rows >= M point past the end, so
    # their loads return zero and their stores drop.
    inj_oob = fx.Int32(M * INJ_STRIDE)
    if const_expr(COMBINE):
        ia = [
            _load(
                inj, a_in[t].select(arows[t] * INJ_STRIDE + s, inj_oob), 1, fx.BFloat16
            )
            for t in range_constexpr(MG)
        ]
        ic = [
            [
                _load(
                    inj,
                    (crows[t][i] < M).select(crows[t][i] * INJ_STRIDE + s, inj_oob),
                    1,
                    fx.BFloat16,
                )
                for i in range_constexpr(4)
            ]
            for t in range_constexpr(MG)
        ]
    bvs = [[None] * steps for _ in range_constexpr(_CPW)]
    rvs = [[None] * steps for _ in range_constexpr(MG)]
    yvs = [[None] * steps for _ in range_constexpr(MG)]
    for ki in range_constexpr(steps):
        for c in range_constexpr(_CPW):
            if const_expr(PACKED):
                off = (
                    tiles[c] * (K // 32) + sp * chunk_steps + w0 + ki
                ) * 512 + lane * 8
            else:
                off = ns[c] * K + k0 + ki * 32 + kg
            bvs[c][ki] = _load(w, off, 8, fx.BFloat16)
        for t in range_constexpr(MG):
            rvs[t][ki] = _load(
                res,
                a_in[t].select(arows[t] * K + k0 + ki * 32 + kg, fx.Int32(M * K)),
                8,
                fx.BFloat16,
            )
            if const_expr(COMBINE):
                yvs[t][ki] = _load(
                    y,
                    a_in[t].select(
                        arows[t] * hs + (k0 - s * hs) + ki * 32 + kg, fx.Int32(M * hs)
                    ),
                    8,
                    fx.BFloat16,
                )
    rocdl.sched_barrier(0)

    acc_r = [[fx.Vector.filled(4, 0.0, fx.Float32)] * MG for _ in range_constexpr(_CPW)]
    acc_y = [[fx.Vector.filled(4, 0.0, fx.Float32)] * MG for _ in range_constexpr(_CPW)]
    for ki in range_constexpr(steps):
        for t in range_constexpr(MG):
            for c in range_constexpr(_CPW):
                acc_r[c][t] = _mfma32(rvs[t][ki], bvs[c][ki], acc_r[c][t])
                if const_expr(COMBINE):
                    acc_y[c][t] = _mfma32(yvs[t][ki], bvs[c][ki], acc_y[c][t])

    # Window w0 + ki is combined by column group (w0 + ki) % groups only.
    for ki in range_constexpr(steps):
        if nt == (w0 + ki) % groups:
            for t in range_constexpr(MG):
                if const_expr(COMBINE):
                    g = _gate(ia[t], HC)
                    rv = rvs[t][ki].to(fx.Float32)
                    yv = yvs[t][ki].to(fx.Float32)
                    cb = fx.Vector.from_elements(
                        [rv[e] + yv[e] * g for e in range_constexpr(8)],
                        dtype=fx.Float32,
                    ).to(fx.BFloat16)
                    _store(
                        r2,
                        a_in[t].select(
                            arows[t] * K + k0 + ki * 32 + kg, fx.Int32(M * K)
                        ),
                        cb,
                        fx.BFloat16,
                        8,
                    )
                else:
                    cb = rvs[t][ki]
                cf = cb.to(fx.Float32)
                sq = cf[0] * cf[0]
                for e in range_constexpr(1, 8):
                    sq = sq + cf[e] * cf[e]
                # Lanes l, l^16, l^32, l^48 hold the same row's K groups.
                for sh in range_constexpr(2):
                    sq = sq + fx.Float32(
                        gpu.shuffle(sq, fx.Int32(16 << sh), fx.Int32(64), mode="xor")
                    )
                if (lane < 16) & a_in[t]:
                    _store(
                        sq_out,
                        (sp * chunk_steps + w0 + ki) * M + arows[t],
                        sq,
                        fx.Float32,
                    )

    # Gated partial dots P = r @ W + g * (y @ W); entry e = (t * CPW + c) * 4 + i.
    pw = []
    for t in range_constexpr(MG):
        if const_expr(COMBINE):
            gs = [_gate(ic[t][i], HC) for i in range_constexpr(4)]
        for c in range_constexpr(_CPW):
            for i in range_constexpr(4):
                v = acc_r[c][t][i]
                if const_expr(COMBINE):
                    v = v + gs[i] * acc_y[c][t][i]
                pw.append(v)
    n_e = len(pw)
    if const_expr(WAVES > 1):
        # Sum the waves' partials through LDS; wave e % WAVES stores entry e.
        base = _lds_base(WAVES * n_e * 64)
        for e in range_constexpr(n_e):
            fx.ptr_store(
                pw[e].ir_value(), _lds_f32(base, ((wv * n_e + e) * 64 + lane) * 4)
            )
        gpu.barrier()
    for e in range_constexpr(n_e):
        t, c, i = e // (_CPW * 4), e // 4 % _CPW, e % 4
        row = crows[t][i]
        if const_expr(WAVES > 1):
            if wv == fx.Int32(e % WAVES):
                tot = fx.Float32(0.0)
                for j in range_constexpr(WAVES):
                    tot = tot + _lds_load_f32(
                        base, fx.Int32((j * n_e + e) * 256) + lane * 4
                    )
                if row < M:
                    _store(p, (sp * M + row) * NP + ns[c], tot, fx.Float32)
        elif row < M:
            _store(p, (sp * M + row) * NP + ns[c], pw[e], fx.Float32)


@flyc.kernel
def _gr_splitk_reduce(
    P: fx.Tensor,  # [SPLIT, M, NP] f32
    SQ: fx.Tensor,  # [SPLIT, STEPS, M] f32
    PK: fx.Tensor,  # [M, NP] bf16
    RR: fx.Tensor,  # [M, HC] f32
    M: fx.Constexpr[int],
    HC: fx.Constexpr[int],
    HS: fx.Constexpr[int],
    NP: fx.Constexpr[int],
    LOWRANK: fx.Constexpr[int],
    SPLIT: fx.Constexpr[int],
    STEPS: fx.Constexpr[int],
    EPS: fx.Constexpr[float],
):
    """Grid (M, NP / 64), one wave per 64 columns of a row."""
    lane = fx.Int32(gpu.thread_id("x"))
    row = fx.Int32(gpu.block_id("x"))
    nb = fx.Int32(gpu.block_id("y"))
    n = nb * 64 + lane
    p = fx.rocdl.make_buffer_tensor(P, max_size=False)
    sq = fx.rocdl.make_buffer_tensor(SQ, max_size=False)
    pk = fx.rocdl.make_buffer_tensor(PK, max_size=False)
    rr_out = fx.rocdl.make_buffer_tensor(RR, max_size=False)
    sps = SPLIT // HC
    per = sps * STEPS
    pv = [
        _load(p, (sp * M + row) * NP + n, 1, fx.Float32)[0]
        for sp in range_constexpr(SPLIT)
    ]
    # Stream s's square partials are its (split, window) pairs; each wave sums
    # every stream itself instead of sharing them through LDS.
    sqv = [
        [
            _load(
                sq,
                ((fx.Int32(j * 64) + lane) < per).select(
                    (fx.Int32(st * per + j * 64) + lane) * M + row,
                    fx.Int32(SPLIT * STEPS * M),
                ),
                1,
                fx.Float32,
            )[0]
            for j in range_constexpr((per + 63) // 64)
        ]
        for st in range_constexpr(HC)
    ]
    rrs = []
    for st in range_constexpr(HC):
        tot = sqv[st][0]
        for j in range_constexpr(1, len(sqv[st])):
            tot = tot + sqv[st][j]
        tot = _wave_sum(tot)
        rrs.append(fmath.rsqrt(tot * fx.Float32(1.0 / HS) + fx.Float32(EPS)))
    rr_lane = rrs[0]
    for st in range_constexpr(1, HC):
        rr_lane = (lane == fx.Int32(st)).select(rrs[st], rr_lane)
    if (nb == 0) & (lane < HC):
        _store(rr_out, row * HC + lane, rr_lane, fx.Float32)
    dot = fx.Float32(0.0)
    for st in range_constexpr(HC):
        acc = pv[st * sps]
        for j in range_constexpr(1, sps):
            acc = acc + pv[st * sps + j]
        dot = dot + rrs[st] * acc
    v = dot * fx.Float32(1.0 / HC)
    out = (n < LOWRANK).select(v * _sigmoid(v), dot)
    _store(pk, row * NP + n, out.to(fx.BFloat16), fx.BFloat16)


def _up_operands(wu, nw, nt, lane, K, HC, LOWRANK, W_LEN, NW_F32, PACKED):
    """B fragments, (1 + w) and the output column of an up wave.

    Output columns interleave the streams: ``HC`` adjacent lanes hold the
    streams of one channel, so the stream mean is ``log2(HC)`` xor shuffles.
    """
    hs = K // HC
    col = nt * _TILE + lane % 16
    st = col % HC
    ch = col // HC
    wrow = st * hs + ch
    bvs = [
        (
            _load(wu, (nt * (LOWRANK // 32) + ki) * 512 + lane * 8, 8, fx.BFloat16)
            if PACKED
            else _load(wu, wrow * LOWRANK + ki * 32 + lane // 16 * 8, 8, fx.BFloat16)
        )
        for ki in range(LOWRANK // 32)
    ]
    widx = ch if W_LEN != K else wrow
    nwv = _load(nw, widx, 1, fx.Float32 if NW_F32 else fx.BFloat16)[0]
    return bvs, fx.Float32(1.0) + nwv.to(fx.Float32), st, ch, wrow


def _a_window(base, rpad, row, ki, lane):
    """Eight staged BF16 low-rank values of ``row`` for K window ``ki``."""
    return fx.Vector(
        lds_vec_load(
            base,
            fx.Int32(row * rpad + ki * 32 + lane // 16 * 8) * fx.Int32(2),
            fx.Vector.make_type(8, fx.BFloat16),
            fx.BFloat16,
            align=16,
        )
    )


@flyc.kernel
def _gr_splitk_up(
    PK: fx.Tensor,  # [M, NP] bf16; low-rank activations in columns [0, LOWRANK)
    WU: fx.Tensor,  # [K, LOWRANK] bf16 (stream-interleaved and MFMA-packed iff PACKED)
    R2: fx.Tensor,  # [M, K] bf16
    RR: fx.Tensor,  # [M, HC] f32
    NW: fx.Tensor,  # [W_LEN] bf16 or f32
    O: fx.Tensor,  # [M, HS] bf16
    M: fx.Constexpr[int],
    K: fx.Constexpr[int],
    HC: fx.Constexpr[int],
    NP: fx.Constexpr[int],
    LOWRANK: fx.Constexpr[int],
    W_LEN: fx.Constexpr[int],
    MG: fx.Constexpr[int],
    NW_F32: fx.Constexpr[bool],
    PACKED: fx.Constexpr[bool],
):
    """Grid (K / 64, m groups); each wave owns one 16-column output tile."""
    tid = fx.Int32(gpu.thread_id("x"))
    lane = tid % 64
    nt = fx.Int32(gpu.block_id("x")) * _UP_WAVES + tid // 64
    row0 = fx.Int32(gpu.block_id("y")) * (MG * _TILE)
    hs = K // HC
    pk = fx.rocdl.make_buffer_tensor(PK, max_size=False)
    wu = fx.rocdl.make_buffer_tensor(WU, max_size=False)
    r2 = fx.rocdl.make_buffer_tensor(R2, max_size=False)
    rr = fx.rocdl.make_buffer_tensor(RR, max_size=False)
    nw = fx.rocdl.make_buffer_tensor(NW, max_size=False)
    out = fx.rocdl.make_buffer_tensor(O, max_size=False)
    bvs, onepw, st, ch, wrow = _up_operands(
        wu, nw, nt, lane, K, HC, LOWRANK, W_LEN, NW_F32, PACKED
    )
    rows = [
        row0 + t * _TILE + lane // 16 * 4 + i
        for t in range_constexpr(MG)
        for i in range_constexpr(4)
    ]
    r2vs = [
        _load(r2, (r < M).select(r * K + wrow, fx.Int32(M * K)), 1, fx.BFloat16)[0]
        for r in rows
    ]
    rrvs = [
        _load(rr, (r < M).select(r * HC + st, fx.Int32(M * HC)), 1, fx.Float32)[0]
        for r in rows
    ]

    # Stage this group's [MG*16, LOWRANK] low-rank tile once per workgroup;
    # rows >= M read past the end of PK and stage zeros.
    rpad = LOWRANK + _LDS_ROW_PAD
    cpr = LOWRANK // 8
    chunks = MG * _TILE * cpr
    threads = 64 * _UP_WAVES
    base = _lds_base(MG * _TILE * rpad // 2)
    vals = []
    for c0 in range_constexpr(0, chunks, threads):
        c = fx.Int32(c0) + tid
        grow = row0 + c // cpr
        vals.append(
            _load(
                pk,
                (grow < M).select(grow * NP + c % cpr * 8, fx.Int32(M * NP)),
                8,
                fx.BFloat16,
            )
        )
    for j in range_constexpr(len(vals)):
        c = fx.Int32(j * threads) + tid
        ptr = lds_typed_ptr(
            base,
            fx.BFloat16.ir_type,
            align=16,
            byte_offset=(c + c // cpr) * fx.Int32(16),
        )
        if const_expr((j + 1) * threads <= chunks):  # noqa: SIM114
            fx.ptr_store(vals[j].ir_value(), ptr)
        elif c < chunks:
            fx.ptr_store(vals[j].ir_value(), ptr)
    gpu.barrier()

    accs = [fx.Vector.filled(4, 0.0, fx.Float32)] * MG
    for ki in range_constexpr(LOWRANK // 32):
        for t in range_constexpr(MG):
            accs[t] = _mfma32(
                _a_window(base, rpad, t * _TILE + lane % 16, ki, lane), bvs[ki], accs[t]
            )

    for j in range_constexpr(MG * 4):
        xn = (r2vs[j].to(fx.Float32) * rrvs[j] * onepw).to(fx.BFloat16)
        value = _stream_mean(xn.to(fx.Float32) * _sigmoid(accs[j // 4][j % 4]), HC)
        if (rows[j] < M) & (lane % HC == 0):
            _store(out, rows[j] * hs + ch, value.to(fx.BFloat16), fx.BFloat16)


@flyc.kernel
def _gr_splitk_reduce_up(
    P: fx.Tensor,  # [SPLIT, M, NP] f32
    SQ: fx.Tensor,  # [SPLIT, STEPS, M] f32
    WU: fx.Tensor,  # [K, LOWRANK] bf16 (stream-interleaved and MFMA-packed iff PACKED)
    R2: fx.Tensor,  # [M, K] bf16
    NW: fx.Tensor,  # [W_LEN] bf16 or f32
    O: fx.Tensor,  # [M, HS] bf16
    PK: fx.Tensor,  # [M, NP] bf16; only the inject columns are written
    M: fx.Constexpr[int],
    K: fx.Constexpr[int],
    HC: fx.Constexpr[int],
    NP: fx.Constexpr[int],
    LOWRANK: fx.Constexpr[int],
    SPLIT: fx.Constexpr[int],
    STEPS: fx.Constexpr[int],
    W_LEN: fx.Constexpr[int],
    NW_F32: fx.Constexpr[bool],
    PACKED: fx.Constexpr[bool],
    NEED_INJ: fx.Constexpr[bool],
    EPS: fx.Constexpr[float],
):
    """``_gr_splitk_reduce`` + ``_gr_splitk_up`` for M <= 16 in one dispatch.

    Grid (K / 64,). Every workgroup re-reduces the split partials of all rows
    (cheap while M * SPLIT * LOWRANK is small); wave s computes stream s's
    rrms. Workgroup 0 also writes the inject columns iff NEED_INJ.
    """
    tid = fx.Int32(gpu.thread_id("x"))
    lane = tid % 64
    wid = tid // 64
    bid = fx.Int32(gpu.block_id("x"))
    nt = bid * _UP_WAVES + wid
    hs = K // HC
    sps = SPLIT // HC
    per = sps * STEPS
    threads = 64 * _UP_WAVES
    p = fx.rocdl.make_buffer_tensor(P, max_size=False)
    sq = fx.rocdl.make_buffer_tensor(SQ, max_size=False)
    wu = fx.rocdl.make_buffer_tensor(WU, max_size=False)
    r2 = fx.rocdl.make_buffer_tensor(R2, max_size=False)
    nw = fx.rocdl.make_buffer_tensor(NW, max_size=False)
    out = fx.rocdl.make_buffer_tensor(O, max_size=False)
    pk = fx.rocdl.make_buffer_tensor(PK, max_size=False)
    p_oob = fx.Int32(SPLIT * M * NP)
    bvs, onepw, st, ch, wrow = _up_operands(
        wu, nw, nt, lane, K, HC, LOWRANK, W_LEN, NW_F32, PACKED
    )
    rows = [lane // 16 * 4 + i for i in range_constexpr(4)]
    r2vs = [
        _load(r2, (r < M).select(r * K + wrow, fx.Int32(M * K)), 1, fx.BFloat16)[0]
        for r in rows
    ]
    # This thread's low-rank columns, for every split and row.
    cols = [
        fx.Int32(c * threads) + tid for c in range_constexpr(-(-LOWRANK // threads))
    ]
    pv = [
        [
            [
                _load(
                    p,
                    (col < LOWRANK).select((sp * M + r) * NP + col, p_oob),
                    1,
                    fx.Float32,
                )[0]
                for sp in range_constexpr(SPLIT)
            ]
            for r in range_constexpr(M)
        ]
        for col in cols
    ]
    # Inject partials: in workgroup 0, thread t holds split t // HC, column t % HC.
    if const_expr(NEED_INJ):
        assert SPLIT * HC <= threads, "the caller must not fuse this inject reduction"
        inj_ok = (bid == 0) & (tid < SPLIT * HC)
        ijv = [
            _load(
                p,
                inj_ok.select((tid // HC * M + r) * NP + LOWRANK + tid % HC, p_oob),
                1,
                fx.Float32,
            )[0]
            for r in range_constexpr(M)
        ]
    sqv = [
        [
            _load(
                sq,
                (((fx.Int32(j * 64) + lane) < per) & (wid < HC)).select(
                    (wid * per + j * 64 + lane) * M + r, fx.Int32(SPLIT * STEPS * M)
                ),
                1,
                fx.Float32,
            )[0]
            for j in range_constexpr((per + 63) // 64)
        ]
        for r in range_constexpr(M)
    ]

    # LDS: the [16, rpad] BF16 A tile, then rrms [16, HC] and the inject
    # partial sums [inj_waves, 16, HC] in f32.
    rpad = LOWRANK + _LDS_ROW_PAD
    rr_off = _TILE * rpad * 2
    ij_off = rr_off + _TILE * HC * 4
    inj_waves = -(-(SPLIT * HC) // 64)
    base = _lds_base((ij_off + inj_waves * _TILE * HC * 4) // 4)

    for r in range_constexpr(M):
        tot = sqv[r][0]
        for j in range_constexpr(1, len(sqv[r])):
            tot = tot + sqv[r][j]
        rr = fmath.rsqrt(_wave_sum(tot) * fx.Float32(1.0 / hs) + fx.Float32(EPS))
        if (lane == 0) & (wid < HC):
            fx.ptr_store(
                rr.ir_value(), _lds_f32(base, fx.Int32(rr_off + r * HC * 4) + wid * 4)
            )
    gpu.barrier()
    rrl = [
        [
            _lds_load_f32(base, fx.Int32(rr_off + (r * HC + s) * 4))
            for s in range_constexpr(HC)
        ]
        for r in range_constexpr(M)
    ]
    for c in range_constexpr(len(cols)):
        for r in range_constexpr(M):
            dot = fx.Float32(0.0)
            for s in range_constexpr(HC):
                acc = pv[c][r][s * sps]
                for j in range_constexpr(1, sps):
                    acc = acc + pv[c][r][s * sps + j]
                dot = dot + rrl[r][s] * acc
            v = dot * fx.Float32(1.0 / HC)
            a = (v * _sigmoid(v)).to(fx.BFloat16)
            ptr = lds_typed_ptr(
                base,
                fx.BFloat16.ir_type,
                align=2,
                byte_offset=(fx.Int32(r * rpad) + cols[c]) * 2,
            )
            if const_expr(LOWRANK % threads == 0):  # noqa: SIM114
                fx.ptr_store(a.ir_value(), ptr)
            elif cols[c] < LOWRANK:
                fx.ptr_store(a.ir_value(), ptr)
    # Inject columns: scale each split by its stream's rrms, sum the splits of a
    # column (lanes equal mod HC) in the wave, then across waves through LDS.
    sp_t = tid // HC
    for r in range_constexpr(M if NEED_INJ else 0):
        rr_t = rrl[r][0]
        for s in range_constexpr(1, HC):
            rr_t = (sp_t // sps == fx.Int32(s)).select(rrl[r][s], rr_t)
        v = rr_t * ijv[r]
        for b in range_constexpr((64 // HC).bit_length() - 1):
            v = v + fx.Float32(
                gpu.shuffle(v, fx.Int32(HC << b), fx.Int32(64), mode="xor")
            )
        if (lane < HC) & (wid < inj_waves):
            fx.ptr_store(
                v.ir_value(),
                _lds_f32(
                    base,
                    fx.Int32(ij_off + r * HC * 4) + wid * (_TILE * HC * 4) + lane * 4,
                ),
            )
    gpu.barrier()
    if const_expr(NEED_INJ):  # noqa: SIM102 (trace-time, then runtime)
        if (bid == 0) & (tid < HC):
            for r in range_constexpr(M):
                tot = fx.Float32(0.0)
                for w in range_constexpr(inj_waves):
                    tot = tot + _lds_load_f32(
                        base, fx.Int32(ij_off + (w * _TILE + r) * HC * 4) + tid * 4
                    )
                _store(pk, r * NP + LOWRANK + tid, tot.to(fx.BFloat16), fx.BFloat16)

    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    for ki in range_constexpr(LOWRANK // 32):
        acc = _mfma32(_a_window(base, rpad, lane % 16, ki, lane), bvs[ki], acc)

    for i in range_constexpr(4):
        rr_i = _lds_load_f32(base, fx.Int32(rr_off) + (rows[i] * HC + st) * 4)
        xn = (r2vs[i].to(fx.Float32) * rr_i * onepw).to(fx.BFloat16)
        value = _stream_mean(xn.to(fx.Float32) * _sigmoid(acc[i]), HC)
        if (rows[i] < M) & (lane % HC == 0):
            _store(out, rows[i] * hs + ch, value.to(fx.BFloat16), fx.BFloat16)


def _launch(
    RES: fx.Tensor,
    Y: fx.Tensor,
    INJ: fx.Tensor,
    W: fx.Tensor,
    NW: fx.Tensor,
    WU: fx.Tensor,
    R2: fx.Tensor,
    P: fx.Tensor,
    SQ: fx.Tensor,
    PK: fx.Tensor,
    RR: fx.Tensor,
    O: fx.Tensor,
    M: fx.Constexpr[int],
    K: fx.Constexpr[int],
    HC: fx.Constexpr[int],
    NP: fx.Constexpr[int],
    LOWRANK: fx.Constexpr[int],
    SPLIT: fx.Constexpr[int],
    WAVES: fx.Constexpr[int],
    MG: fx.Constexpr[int],
    FUSE: fx.Constexpr[bool],
    INJ_STRIDE: fx.Constexpr[int],
    W_LEN: fx.Constexpr[int],
    NW_F32: fx.Constexpr[bool],
    COMBINE: fx.Constexpr[bool],
    PACKED: fx.Constexpr[bool],
    NEED_INJ: fx.Constexpr[bool],
    EPS: fx.Constexpr[float],
    stream: fx.Stream,
):
    mgroups = ((M + _TILE - 1) // _TILE + MG - 1) // MG
    steps = K // SPLIT // 32
    _gr_splitk_down(
        RES,
        Y,
        INJ,
        W,
        R2,
        P,
        SQ,
        M,
        K,
        HC,
        NP,
        SPLIT,
        MG,
        WAVES,
        INJ_STRIDE,
        COMBINE,
        PACKED,
    ).launch(
        grid=(NP // (_TILE * _CPW), SPLIT, mgroups), block=(64 * WAVES,), stream=stream
    )
    # Mix-only calls read the residual itself in place of r2.
    r2 = R2 if COMBINE else RES
    if const_expr(FUSE):
        _gr_splitk_reduce_up(
            P,
            SQ,
            WU,
            r2,
            NW,
            O,
            PK,
            M,
            K,
            HC,
            NP,
            LOWRANK,
            SPLIT,
            steps,
            W_LEN,
            NW_F32,
            PACKED,
            NEED_INJ,
            EPS,
        ).launch(
            grid=(K // (_TILE * _UP_WAVES),), block=(64 * _UP_WAVES,), stream=stream
        )
    else:
        _gr_splitk_reduce(
            P, SQ, PK, RR, M, HC, K // HC, NP, LOWRANK, SPLIT, steps, EPS
        ).launch(grid=(M, NP // 64), block=(64,), stream=stream)
        _gr_splitk_up(
            PK, WU, r2, RR, NW, O, M, K, HC, NP, LOWRANK, W_LEN, MG, NW_F32, PACKED
        ).launch(
            grid=(K // (_TILE * _UP_WAVES), mgroups),
            block=(64 * _UP_WAVES,),
            stream=stream,
        )


@functools.cache
def _device_launcher(device_index):
    """A launcher per device: a FlyDSL artifact loads its module into the device
    current at its first launch, and a JitFunction reuses its artifacts."""
    return flyc.jit(_launch)


def splitk_decode_supported(tokens, hidden, n_pad, hc_count, lowrank, need_inj, packed):
    """Whether :func:`flydsl_gr_splitk_decode` should handle this call.

    ``packed`` is whether packed weights are given. The caller has already
    checked ``hidden / hc_count`` against :data:`~.common.STREAM_DIM_ALIGN`, so
    every stream splits into whole :data:`_WAVE_K` chunks.
    """
    lo, hi = SPLITK_PACKED_ROWS if packed else SPLITK_ROWS
    return (
        lo <= tokens <= hi
        and hc_count in (1, 2, 4)
        and (hidden // hc_count) % _WAVE_K == 0
        and n_pad % 64 == 0
        and lowrank % 32 == 0
        and 0 < lowrank <= 512
        and n_pad >= lowrank + (hc_count if need_inj else 0)
    )


def pack_gr_decode_weights(w_down_merged, w_up, hc_count):
    """MFMA-ordered copies of the folded merged down weight and the up weight.

    Build once after weight loading and pass as ``packed_weights``. Uses the
    layout of :func:`aiter.ops.flydsl.hc_mix.pack_hc_weights`; the up weight's
    rows are interleaved across streams first.
    """
    n_pad, hidden = w_down_merged.shape
    lowrank = w_up.shape[1]
    if (
        w_down_merged.dtype != torch.bfloat16
        or w_up.dtype != torch.bfloat16
        or w_up.shape != (hidden, lowrank)
        or n_pad % 16
        or hidden % 32
        or lowrank % 32
        or hidden % hc_count
    ):
        raise ValueError(
            "pack_gr_decode_weights needs bf16 [n_pad, hidden] and [hidden, lowrank] "
            "weights with n_pad % 16 == 0 and hidden, lowrank % 32 == 0"
        )

    def pack(w):
        n, k = w.shape
        return w.reshape(n // 16, 16, k // 32, 4, 8).permute(0, 2, 3, 1, 4).contiguous()

    interleaved = (
        w_up.reshape(hc_count, hidden // hc_count, lowrank)
        .permute(1, 0, 2)
        .reshape(hidden, lowrank)
    )
    return pack(w_down_merged), pack(interleaved)


def check_packed_weights(packed_weights, w_down_merged, w_up):
    """Reject packed copies whose shape or device does not match the weights."""
    n_pad, hidden = w_down_merged.shape
    lowrank = w_up.shape[1]
    want = (
        (n_pad // 16, hidden // 32, 4, 16, 8),
        (hidden // 16, lowrank // 32, 4, 16, 8),
    )
    if len(packed_weights) != 2 or any(
        t.shape != s
        or t.dtype != torch.bfloat16
        or t.device != w_up.device
        or not t.is_contiguous()
        for t, s in zip(packed_weights, want)
    ):
        raise ValueError(
            "packed_weights must be pack_gr_decode_weights(w_down_merged, w_up, hc_count)"
        )


def flydsl_gr_splitk_decode(
    residual,
    block_output,
    injection,
    norm_weight,
    w_up,
    w_down_merged,
    lowrank,
    hc_count,
    eps,
    need_inj,
    stream,
    packed_weights=None,
):
    """Returns ``(r2, block_input, inj_next)``; see the module docstring.

    Inputs are validated by the caller and ``stream`` is the raw current stream.
    ``w_down_merged`` has ``(1 + norm_weight)`` folded in; ``packed_weights`` is
    :func:`pack_gr_decode_weights` of the same weights, or ``None`` to read
    them in place.
    """
    tokens, hidden = residual.shape
    n_pad = w_down_merged.shape[0]
    dev = residual.device
    combine = block_output is not None
    hs = hidden // hc_count
    # Fused reduce + up while M * lowrank is small; there, four waves per down
    # workgroup cut the partials it re-reads. Otherwise one wave per K chunk.
    fuse = tokens * lowrank <= _FUSE_ELEMS
    waves = next(w for w in (4, 2, 1) if hs % (w * _WAVE_K) == 0) if fuse else 1
    split = hidden // (waves * _WAVE_K)
    # The fused kernel holds one inject partial per thread of its workgroup 0.
    if fuse and need_inj and split * hc_count > 64 * _UP_WAVES:
        fuse, waves, split = False, 1, hidden // _WAVE_K
    mg = min(-(-tokens // _TILE), 2)
    w_dn, w_upk = (w_down_merged, w_up) if packed_weights is None else packed_weights
    r2 = torch.empty_like(residual) if combine else residual
    partial = torch.empty(split, tokens, n_pad, dtype=torch.float32, device=dev)
    sq = torch.empty(
        split, hidden // split // 32, tokens, dtype=torch.float32, device=dev
    )
    packed = torch.empty(tokens, n_pad, dtype=torch.bfloat16, device=dev)
    rrms = torch.empty(tokens, hc_count, dtype=torch.float32, device=dev)
    x = torch.empty(tokens, hs, dtype=torch.bfloat16, device=dev)
    nw = norm_weight.reshape(-1)
    nw_f32 = nw.dtype == torch.float32
    if not nw_f32 and nw.dtype != torch.bfloat16:
        nw, nw_f32 = nw.float(), True
    consts = (
        tokens,
        hidden,
        hc_count,
        n_pad,
        lowrank,
        split,
        waves,
        mg,
        fuse,
        injection.stride(0) if combine else hc_count,
        nw.numel(),
        nw_f32,
        combine,
        packed_weights is not None,
        bool(need_inj),
        float(eps),
    )
    _run_compiled(
        _device_launcher(dev.index),
        residual,
        block_output if combine else residual,
        injection if combine else residual,
        w_dn,
        nw.contiguous(),
        w_upk,
        r2,
        partial,
        sq,
        packed,
        rrms,
        x,
        *consts,
        fx.Stream(stream),
        specialization_key=consts,
    )
    inj_next = packed[:, lowrank : lowrank + hc_count] if need_inj else None
    return r2, x, inj_next
