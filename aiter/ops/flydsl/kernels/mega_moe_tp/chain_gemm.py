# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Technique source: amd-kernels moe/mxfp4_h6144_i768_e128_top4/ (gemm1_a4w4_id_rows.py, gemm2_a4w4_id_rows.py, shared_gemm1_a8w8.py, shared_gemm2_a8w8.py, routing_ids.py)

"""Expert GEMM kernels of MegaMoeTP's chain of launches (``chain.py``; E128 top-4, H6144 / I768, MXFP4 routed
experts + MXFP8 shared expert, gfx950), FlyDSL.

One launch per GEMM: the first ``nsh`` workgroups run the shared expert's unsplit MXFP8 tiles, the rest run the
routed MXFP4 tiles, so the shared expert streams next to the routed experts and costs no extra launch:

* ``compile_gemm1_shared_first``: routed gate/up GEMM + SwiGLU + MXFP4 quant (each workgroup builds its 16-row
  expert block in-kernel from ``topk_ids``, ``wave_expert`` / ``wave_block_rows``: no sort launch, no global
  atomics), and the shared gate/up GEMM + SwiGLU + MXFP8 quant.
* ``compile_gemm2_shared_first``: routed down GEMM (weighted BF16 slot rows, one writer per (token, slot)) and the
  shared down GEMM (BF16, one writer per token).

K-waves sum their FP32 partials through LDS in rank order, so every output is the same bits for any (kw, pf, tile)
choice that keeps the K order; the tile / prefetch knobs are tuning only.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from .. import buffer_ops
from ..minimax_m3_moe_prefill.moe_mxfp4.gemm1_prefill import _swiglu_oai
from ..moe_sorting_onewg import _raw, _wave_incl_scan_i32
from .chain_router import _buf, _buf_load, _buf_store, _e8m0_fp8
from .common import (
    cat8,
    fp4_pack,
    fp8x4_pack,
    lds_atomic_add,
    lds_ld,
    lds_st,
    wave_rank,
)

H, I, E, TOPK = 6144, 768, 128, 4
# GEMM2's slot / shared rows are reduced inside its launch: SC1 (write-through) stores and loads, and the
# 0xFFFF_FFFF sentinel GEMM1's trailing workgroups write over them (no bf16 pair the tiles write is 0xFFFF_FFFF)
SC1 = 16
SUM_COLS = 2048  # columns per reduce workgroup (256 threads x 8 bf16)
SUM_WGS = H // SUM_COLS  # reduce workgroups per row

# ---------------------------------------------------------------- tile primitives


def _hold(xs):
    """Keep the required inline-MFMA latency before any accumulator reads (an LLVM inline-asm
    struct type cannot have exactly one member: a single output is returned as a vector).
    """
    if len(xs) == 1:
        return [
            llvm.inline_asm(
                T.vec(4, T.f32),
                [_raw(xs[0])],
                "s_nop 7\ns_nop 7\ns_nop 7",
                "=a,0",
                has_side_effects=True,
            )
        ]
    ty = ir.Type.parse("!llvm.struct<(" + ", ".join(["vector<4xf32>"] * len(xs)) + ")>")
    cons = ",".join(["=a"] * len(xs) + [str(i) for i in range(len(xs))])
    v = llvm.inline_asm(
        ty,
        [_raw(x) for x in xs],
        "s_nop 7\ns_nop 7\ns_nop 7",
        cons,
        has_side_effects=True,
    )
    return [llvm.extractvalue(T.vec(4, T.f32), v, [i]) for i in range(len(xs))]


def _mfma(a, b, acc, sa, sb, b_byte, transpose=False, fp8=False):
    """Native gfx950 scaled MFMA into AGPRs: MXFP4 operands (the routed A4W4 tiles) or, ``fp8``, MXFP8 ones (the
    shared expert's A8W8 tiles; only the ``cbsz`` / ``blgp`` operand-format immediates differ). ``transpose``
    selects GEMM1's C layout. Inline asm, not ``common.mfma``: the intrinsic keeps the accumulators in VGPRs and
    lets LLVM merge and reorder the loads around it (another instruction stream, not measured).
    """
    ty = T.vec(4, T.f32)
    a_byte = 0
    fmt = 0 if fp8 else 4
    if transpose:
        a, b, sa, sb = b, a, sb, sa
        a_byte, b_byte = b_byte, 0
    asm = (
        f"v_mfma_scale_f32_16x16x128_f8f6f4 $0, $1, $2, {'$0' if acc is not None else '0'}, $3, $4 "
        f"op_sel:[{a_byte % 2},{b_byte % 2},0] op_sel_hi:[{a_byte // 2},{b_byte // 2},0] cbsz:{fmt} blgp:{fmt}"
    )
    ops = [_raw(a), _raw(b), _raw(sa), _raw(sb)]
    cons = "=a,v,v,v,v"
    if acc is not None:
        ops.append(_raw(acc))
        cons += ",0"
    return llvm.inline_asm(ty, ops, asm, cons, has_side_effects=True)


def _load8(buf, off, soff, plane=16):
    """Two 16-byte loads ``plane`` dwords apart as one 8-dword MFMA operand (MXFP8 tiles'
    wider K-step load); ``soff`` is in bytes."""
    lo = Vec(_buf_load(buf, off, 4, soff=soff // 4))
    hi = Vec(_buf_load(buf, off + plane, 4, soff=soff // 4))
    return cat8(lo, hi)


# ---------------------------------------------------------------- 16-row expert blocks from topk_ids


HIST = 256  # 128 experts, 64 per-lane dummy slots; 64 lanes x 16 B zeroed in one store


TAB = 80  # 16 rows, 64 per-lane dummy slots


WAVE_BYTES = (HIST + TAB) * 4  # one wave's LDS slice


def wave_expert(ids, m, block, lane, hb, pairs):
    """(expert of canonical 16-row block ``block``, its first rank, number of blocks, the
    lane's pair ids).

    Args:
        hb: the wave's ``WAVE_BYTES`` LDS slice.
        pairs: the pair slots scanned, a compile-time multiple of 64 that is >= M * 4
            (``id_pairs_for(m)``). Required, with no default: a
            capacity below M * 4 would silently leave the trailing tokens unrouted.

    A routing id outside ``[0, E)`` (negative or >= E, e.g. a padding / dropped-token marker) is
    ignored: it lands in the lane's private dummy slot and matches no expert, so it neither
    perturbs the histogram nor any block's rows.
    """
    n_pairs = m * TOPK
    ir_ = _buf(ids, n_pairs * 4)
    vals = []
    for c in range_constexpr(pairs // 64):
        q = lane + c * 64
        v = fx.Int32(_buf_load(ir_, q))
        vals.append((q < n_pairs).select(v, fx.Int32(-1)))
    lds_st(hb, lane * 16, Vec.from_elements([fx.Int32(0)] * 4, fx.Int32), 16)
    lds_st(hb, HIST * 4 + lane * 4, fx.Int32(m))
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    for c in range_constexpr(len(vals)):
        slot = ((vals[c] >= 0) & (vals[c] < E)).select(vals[c], E + lane)
        lds_atomic_add(hb, slot * 4, 1)
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    cc = Vec(lds_ld(hb, lane * 8, T.vec(2, T.i32), 8))
    c0, c1 = fx.Int32(cc[0]), fx.Int32(cc[1])
    # the canonical block order on the counts
    b0, b1 = (c0 + 15) >> 4, (c1 + 15) >> 4
    end = _wave_incl_scan_i32(b0 + b1)
    start = end - b0 - b1
    total = fx.Int32(fx.rocdl.readlane(T.i32, end, fx.Int32(63)))
    has = (block >= start) & (block < end)
    mask = fx.Int64(fx.rocdl.ballot(T.i64, has))
    winner = (mask != fx.Int64(0)).select(fx.math.cttz(mask).to(fx.Int32), fx.Int32(0))
    second = block >= start + b0
    local_e = lane * 2 + second.select(fx.Int32(1), fx.Int32(0))
    local_s = second.select(start + b0, start)
    expert = fx.Int32(fx.rocdl.readlane(T.i32, local_e, winner))
    origin = fx.Int32(fx.rocdl.readlane(T.i32, local_s, winner))
    return expert, (block - origin) * 16, total, vals


def wave_block_rows(vals, expert, first, lane, hb):
    """This lane's row ``lane % 16`` of the block (token | slot << 24, token M = padding): the
    expert's pairs of rank ``first`` .. ``first + 15`` in pair order, by ballot."""
    run = fx.Int32(0)
    for c in range_constexpr(len(vals)):
        q = lane + c * 64
        match = vals[c] == expert
        below = wave_rank(match)[0]
        r = run + below - first
        slot = (match & (r >= 0) & (r < 16)).select(r, 16 + lane)
        lds_st(hb, HIST * 4 + slot * 4, (q >> 2) | ((q & 3) << 24))
        tot = run + below + match.select(fx.Int32(1), fx.Int32(0))
        run = fx.Int32(fx.rocdl.readlane(T.i32, tot, fx.Int32(63)))
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    return fx.Int32(lds_ld(hb, HIST * 4 + (lane % 16) * 4))


def id_pairs_for(n):
    """Routing pair slots GEMM1 scans in the id-rows tier (a trace-time int, >= 4 * n)."""
    return 64 if n <= 16 else 128 if n <= 32 else 256 if n <= 64 else 512


# ---------------------------------------------------------------- tiles


def _kwave_publish(base, flat, wave, lane, mr):
    """Each K-wave's FP32 partials (``flat``: 4 accumulators per 16 rows) into its LDS slot, then the workgroup
    barrier."""
    for j in range_constexpr(mr * 4):
        lds_st(base, ((wave * mr * 4 + j) * 64 + lane) * 16, flat[j], 16)
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    fx.gpu.barrier()


def _kwave_sum(base, flat, nk, nw, kw, lane, mr):
    """The first K-wave's partials plus the other K-waves' of its columns from LDS, in rank order."""
    vals = [Vec(v) for v in flat]
    for k in range_constexpr(1, kw):
        for j in range_constexpr(mr * 4):
            off = (((nk + k * nw) * mr * 4 + j) * 64 + lane) * 16
            other = Vec(lds_ld(base, off, T.vec(4, T.f32), 16))
            vals[j] = vals[j] + other
    return vals


def _swiglu_amax(vals, mi):
    """Row block ``mi``'s FP32 gate / up sums of one wave's 32 columns -> the SwiGLU values ``y[ni][v]`` and their
    |max| over the 32-column quant group (the lane's 8 values, then the group's four 16-lane quarters).
    """
    y = [
        [
            _swiglu_oai(
                fx.Float32(vals[mi * 4 + ni * 2][v]),
                fx.Float32(vals[mi * 4 + ni * 2 + 1][v]),
            )
            for v in range_constexpr(4)
        ]
        for ni in range_constexpr(2)
    ]
    amax = fx.math.absf(y[0][0])
    for ni in range_constexpr(2):
        for v in range_constexpr(4):
            z = fx.math.absf(y[ni][v])
            amax = (amax > z).select(amax, z)
    for sh in range_constexpr(2):
        z = amax.shuffle_xor(16 << sh, 64)
        amax = (amax > z).select(amax, z)
    return y, amax


def _lds_rows_publish(base, flat, mr, ni, tn, wave, l16, q16):
    """A down tile's FP32 accumulators into LDS as [row, column] (the BF16 writers below read row-major), then the
    workgroup barrier."""
    for mi in range_constexpr(mr):
        for j in range_constexpr(ni):
            v = Vec(flat[mi * ni + j])
            col = wave * (tn // 4) + j * 16 + l16
            for ii in range_constexpr(4):
                off = ((mi * 16 + q16 * 4 + ii) * tn + col) * 4
                lds_st(base, off, v[ii])
    fx.rocdl.s_waitcnt(lgkmcnt=0)
    fx.gpu.barrier()


def _swiglu_quant_store(vals, mr, row0, col, l16, q16, tok, m, qr, ss):
    """FP32 gate/up sums of one wave's 32 columns -> SwiGLU -> MXFP8 codes + e8m0."""
    for mi in range_constexpr(mr):
        y, amax = _swiglu_amax(vals, mi)
        e = _e8m0_fp8(amax)
        scale = (e << 23).bitcast(fx.Float32)
        row = row0 + mi * 16 + l16
        for ni in range_constexpr(2):
            pk = fp8x4_pack(y[ni], scale)
            off = row * I + col + ni * 16 + q16 * 4
            _buf_store(qr, off // 4, pk, mask=tok[mi] < m)
        _buf_store(
            ss,
            row * (I // 32) + col // 32,
            e.to(fx.Int8),
            fx.Int8,
            mask=(tok[mi] < m) & (q16 == 0),
        )


@functools.cache
def compile_shared_gemm1(*, kw=1, pf=3, bm=16):
    """The body of a gate/up tile of ``bm`` rows x 128 / ``kw`` columns: ``kw`` K-waves, ``pf`` K-steps in flight."""
    # a K range starts on an even 128-K step: one weight-scale word covers two steps
    assert kw in (1, 2, 4) and bm in (16, 32, 64) and 48 % kw == 0 and 48 // kw % 2 == 0
    nw = 4 // kw
    tn, kt, mr = nw * 32, 48 // kw, bm // 16

    @flyc.jit
    def tile(base, bid, A, AS, W, WS, Q, S, m):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        nk, kk = wave % nw, wave // nw
        tb, kg = bid, kk
        mb, nb = tb // (I // tn), tb % (I // tn)
        if mb * bm < m:
            col = nb * tn + nk * 32
            ar = _buf(A, m * H, width=4)
            sr = _buf(AS, m * (H // 32))
            wr = _buf(W, 2 * I * H, width=4)
            ws = _buf(WS, I * (H // 16))
            qr = _buf(Q, m * I)
            ss = _buf(S, m * (I // 32), fx.Int8)
            tok = [mb * bm + mi * 16 + l16 for mi in range_constexpr(mr)]
            ad = [
                (tok[mi] * H + kg * (kt * 128) + q16 * 16) // 4
                for mi in range_constexpr(mr)
            ]
            sd = [tok[mi] * (H // 32) // 4 + kg * kt for mi in range_constexpr(mr)]
            wd = [
                [
                    ((col // 16 + ni + gu * 48) * 48 * 2048 + q16 * 256 + l16 * 16) // 4
                    + kg * kt * 512
                    for gu in range_constexpr(2)
                ]
                for ni in range_constexpr(2)
            ]
            swd = [
                ((col // 32 + gu * 24) * 24) * 64 + q16 * 16 + l16 + kg * (kt // 2) * 64
                for gu in range_constexpr(2)
            ]

            def load(k):
                aa = [_load8(ar, ad[mi], k * 128) for mi in range_constexpr(mr)]
                sa = [
                    (fx.Int32(_buf_load(sr, sd[mi], soff=k)) >> (q16 * 8)) & 255
                    for mi in range_constexpr(mr)
                ]
                bb = [
                    [_load8(wr, wd[ni][gu], k * 2048, 256) for gu in range_constexpr(2)]
                    for ni in range_constexpr(2)
                ]
                sb = [
                    _buf_load(ws, swd[gu], soff=(k // 2) * 64)
                    for gu in range_constexpr(2)
                ]
                return aa, sa, bb, sb

            acc = [[[None] * 2 for _ in range(2)] for _ in range(mr)]
            ring = [load(k) for k in range_constexpr(pf)]
            for k in range_constexpr(kt):
                if const_expr(k + pf < kt):
                    ring.append(load(k + pf))
                aa, sa, bb, sb = ring.pop(0)
                for mi in range_constexpr(mr):
                    for ni in range_constexpr(2):
                        for gu in range_constexpr(2):
                            acc[mi][ni][gu] = _mfma(
                                aa[mi],
                                bb[ni][gu],
                                acc[mi][ni][gu],
                                sa[mi],
                                sb[gu],
                                (k % 2) * 2 + ni,
                                True,
                                fp8=True,
                            )
            flat = _hold(
                [
                    acc[mi][ni][gu]
                    for mi in range(mr)
                    for ni in range(2)
                    for gu in range(2)
                ]
            )
            if const_expr(kw > 1):
                _kwave_publish(base, flat, wave, lane, mr)
            if kk == 0:
                vals = _kwave_sum(base, flat, nk, nw, kw, lane, mr)
                _swiglu_quant_store(vals, mr, mb * bm, col, l16, q16, tok, m, qr, ss)

    return tile


@functools.cache
def compile_shared_gemm2(*, tn=256, bm=16, pf=2, sc1=False):
    """The body ``tile(base, bid, A, AS, W, WS, OUT, m)`` of a down-GEMM tile of ``bm`` rows x ``tn`` columns with
    ``pf`` K-steps in flight; the output goes through its ``lds_bytes`` of LDS from ``base``. ``sc1``: write-through
    stores (read by a reduce in the same launch).
    """
    # tn 64: one 16-column subtile per wave, so the wave's half of a 32-column scale word is runtime (wave parity);
    # its bytes are shifted into the even slot
    assert tn in (64, 128, 256, 512) and bm in (16, 32, 64)
    ni, mr = tn // 64, bm // 16

    @flyc.jit
    def tile(base, bid, A, AS, W, WS, OUT, m):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        mb, nb = bid // (H // tn), bid % (H // tn)
        if mb * bm < m:
            ar = _buf(A, m * I, width=4)
            sr = _buf(AS, m * (I // 32))
            wr = _buf(W, H * I, width=4)
            sw = _buf(WS, H * (I // 32))
            if const_expr(sc1):
                out = buffer_ops.create_buffer_resource(
                    OUT, max_size=False, num_records_bytes=m * H * 2
                )
            else:
                out = _buf(OUT, m * H * 2)
            ad = [
                ((mb * bm + mi * 16 + l16) * I + q16 * 16) // 4
                for mi in range_constexpr(mr)
            ]
            sd = [
                (mb * bm + mi * 16 + l16) * (I // 32) // 4 for mi in range_constexpr(mr)
            ]
            wd = [
                ((nb * (tn // 16) + wave * ni + j) * 6 * 2048 + q16 * 256 + l16 * 16)
                // 4
                for j in range_constexpr(ni)
            ]
            swd = [
                ((nb * (tn // 32) + (wave * ni + j) // 2) * 3) * 64 + q16 * 16 + l16
                for j in range_constexpr(ni)
            ]

            def load(k):
                aa = [_load8(ar, ad[mi], k * 128) for mi in range_constexpr(mr)]
                sa = [
                    (fx.Int32(_buf_load(sr, sd[mi], soff=k)) >> (q16 * 8)) & 255
                    for mi in range_constexpr(mr)
                ]
                bb = [_load8(wr, wd[j], k * 2048, 256) for j in range_constexpr(ni)]
                sb = [
                    _buf_load(sw, swd[j], soff=(k // 2) * 64)
                    for j in range_constexpr(ni)
                ]
                if fx.const_expr(ni == 1):
                    sb = [fx.Int32(sb[0]) >> ((wave % 2) * 8)]
                return aa, sa, bb, sb

            acc = [[None] * ni for _ in range(mr)]
            ring = [load(k) for k in range_constexpr(pf)]
            for k in range_constexpr(6):
                if fx.const_expr(k + pf < 6):
                    ring.append(load(k + pf))
                aa, sa, bb, sb = ring.pop(0)
                for mi in range_constexpr(mr):
                    for j in range_constexpr(ni):
                        acc[mi][j] = _mfma(
                            aa[mi],
                            bb[j],
                            acc[mi][j],
                            sa[mi],
                            sb[j],
                            (k % 2) * 2 + j % 2,
                            fp8=True,
                        )
            flat = _hold([acc[mi][j] for mi in range(mr) for j in range(ni)])
            _lds_rows_publish(base, flat, mr, ni, tn, wave, l16, q16)
            for rr in range_constexpr(bm // 8):
                row = rr * 8 + tx // 32
                token = mb * bm + row
                for c in range_constexpr(tn // 64):
                    col = tx % 32 * 2 + c * 64
                    v = Vec(lds_ld(base, (row * tn + col) * 4, T.vec(2, T.f32), 8))
                    pk = v.to(fx.BFloat16).bitcast(fx.Int32)[0]
                    if const_expr(sc1):
                        buffer_ops.buffer_store(
                            pk,
                            out,
                            (token * H + nb * tn + col) // 2,
                            mask=token < m,
                            cache_modifier=SC1,
                        )
                    else:
                        _buf_store(
                            out, (token * H + nb * tn + col) // 2, pk, mask=token < m
                        )

    tile.lds_bytes = bm * tn * 4
    return tile


@functools.cache
def compile_routed_gemm1_id_rows(*, pf=3, pairs=256, prio=None):
    """The body of a routed gate/up tile of 16 rows x 32 columns on four K-waves, ``pf`` K-steps in flight.
    The routed w13 values are read in the checkpoint-order preshuffle layout
    ``[E, 2 (gate, up), I/16, 16-row block]``.
    ``prio=(high, low)``: ``s_setprio high`` for the prologue (routing-id load, histogram, first
    weight loads), ``s_setprio low`` once the first weight loads are issued. No data or instruction
    order change: the outputs are the same bits."""
    assert pairs in (64, 128, 256, 512)
    kw, bm, tn, kt = 4, 16, 32, 12
    route = 4 * 4 * 64 * 16  # the waves' routing slices follow the K-wave exchange

    @flyc.jit
    def routed_tile(base, rb, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        mb, nb, kk = rb // (I // tn), rb % (I // tn), wave
        hb = base + route + wave * WAVE_BYTES
        if const_expr(prio is not None):
            fx.rocdl.s_setprio(prio[0])
        expert, first, blocks, pair_ids = wave_expert(IDS, m, mb, lane, hb, pairs)
        if (tx == 0) & (nb == 0):
            if mb == 0:
                EIDS[rows // 16] = blocks
            if mb < blocks:
                EIDS[mb] = expert
        if mb < blocks:
            col = nb * tn
            ar = _buf(A, m * (H // 2), width=4)
            sr = _buf(AS, m * (H // 32))
            wr = _buf(W, I * H, width=4, base_byte_offset=fx.Int64(expert) * (I * H))
            ws = _buf(WS, E * I * (H // 16))
            qr = _buf(Q, rows * (I // 2), fx.Int16)
            ss = _buf(S, rows * (I // 32), fx.Int8)
            wd = [
                [
                    (
                        (gu * (I // 16) + col // 16 + ni) * 48 * 1024
                        + q16 * 256
                        + l16 * 16
                    )
                    // 4
                    + kk * kt * 256
                    for gu in range_constexpr(2)
                ]
                for ni in range_constexpr(2)
            ]
            swd = [
                ((expert * 48 + col // 16 + ni) * 24) * 64
                + q16 * 16
                + l16
                + kk * (kt // 2) * 64
                for ni in range_constexpr(2)
            ]

            bpre = [
                [_buf_load(wr, wd[ni][gu], 4, cm=2) for gu in range_constexpr(2)]
                for ni in range_constexpr(2)
            ]
            spre = [_buf_load(ws, swd[ni]) for ni in range_constexpr(2)]
            if const_expr(prio is not None):
                fx.rocdl.s_setprio(prio[1])
            # the rows after the first weight loads are in flight
            packed = wave_block_rows(pair_ids, expert, first, lane, hb)
            if (tx < 16) & (nb == 0):
                NV[mb * 16 + tx] = packed
            tok = packed & 0xFFFFFF
            ad = (tok * (H // 2) + kk * (kt * 64) + q16 * 16) // 4
            sd = tok * (H // 32) // 4 + kk * kt

            def load(k):
                aa = _buf_load(ar, ad, 4, soff=k * 16)
                sa = (fx.Int32(_buf_load(sr, sd, soff=k)) >> (q16 * 8)) & 255
                bb = (
                    bpre
                    if k == 0
                    else [
                        [
                            _buf_load(wr, wd[ni][gu], 4, soff=k * 256, cm=2)
                            for gu in range_constexpr(2)
                        ]
                        for ni in range_constexpr(2)
                    ]
                )
                sb = (
                    spre
                    if k == 0
                    else [
                        _buf_load(ws, swd[ni], soff=(k // 2) * 64)
                        for ni in range_constexpr(2)
                    ]
                )
                return aa, sa, bb, sb

            acc = [[None] * 2 for _ in range(2)]
            ring = [load(k) for k in range_constexpr(pf)]
            for k in range_constexpr(kt):
                if const_expr(k + pf < kt):
                    ring.append(load(k + pf))
                aa, sa, bb, sb = ring.pop(0)
                for ni in range_constexpr(2):
                    for gu in range_constexpr(2):
                        acc[ni][gu] = _mfma(
                            aa,
                            bb[ni][gu],
                            acc[ni][gu],
                            sa,
                            sb[ni],
                            (k % 2) * 2 + gu,
                            True,
                        )
            flat = _hold([acc[ni][gu] for ni in range(2) for gu in range(2)])
            _kwave_publish(base, flat, wave, lane, 1)
            if kk == 0:
                vals = _kwave_sum(base, flat, 0, 1, kw, lane, 1)
                y, amax = _swiglu_amax(vals, 0)
                e = (amax.bitcast(fx.Int32) - fx.Int32(0xE00000)) >> 23
                e = (e > 1).select(e, fx.Int32(1))
                scale = (e << 23).bitcast(fx.Float32)
                row = mb * bm + l16
                for ni in range_constexpr(2):
                    pk = fp4_pack(y[ni], scale)
                    off = row * (I // 2) + col // 2 + ni * 8 + q16 * 2
                    _buf_store(qr, off // 2, pk.to(fx.Int16), fx.Int16, mask=tok < m)
                _buf_store(
                    ss,
                    row * (I // 32) + col // 32,
                    e.to(fx.Int8),
                    fx.Int8,
                    mask=(tok < m) & (q16 == 0),
                )

    return routed_tile


@functools.cache
def compile_routed_gemm2_id_rows(*, tn=256, bm=16, pf=2, sc1=False):
    assert tn in (128, 256, 512) and bm == 16
    ni, mr = tn // 64, bm // 16

    @flyc.jit
    def routed_tile(base, rb, A, AS, W, WS, OUT, IDS, WT, EIDS, m, rows):
        tx = fx.thread_idx.x
        lane, wave = tx % 64, tx // 64
        l16, q16 = lane % 16, lane // 16
        mb, nb = rb // (H // tn), rb % (H // tn)
        record = fx.Int32(EIDS[mb])
        blocks = fx.Int32(EIDS[rows // 16])
        fx.rocdl.sched_barrier(0)
        if mb < blocks:
            expert = record & 127
            ar = _buf(A, rows * (I // 2), width=4)
            sr = _buf(AS, rows * (I // 32))
            wr = _buf(
                W,
                H * I // 2,
                width=4,
                base_byte_offset=fx.Int64(expert) * (H * I // 2),
            )
            sw = _buf(WS, E * H * (I // 32))
            if const_expr(sc1):
                out = buffer_ops.create_buffer_resource(
                    OUT, max_size=False, num_records_bytes=m * 4 * H * 2
                )
            else:
                out = _buf(OUT, m * 4 * H * 2)
            ad = [
                ((mb * bm + mi * 16 + l16) * (I // 2) + q16 * 16) // 4
                for mi in range_constexpr(mr)
            ]
            sd = [
                (mb * bm + mi * 16 + l16) * (I // 32) // 4 for mi in range_constexpr(mr)
            ]
            wd = [
                ((nb * (tn // 16) + wave * ni + j) * 6 * 1024 + q16 * 256 + l16 * 16)
                // 4
                for j in range_constexpr(ni)
            ]
            swd = [
                ((expert * (H // 32) + nb * (tn // 32) + (wave * ni + j) // 2) * 3) * 64
                + q16 * 16
                + l16
                for j in range_constexpr(ni)
            ]

            def load(k):
                aa = [
                    _buf_load(ar, ad[mi], 4, soff=k * 16) for mi in range_constexpr(mr)
                ]
                sa = [
                    (fx.Int32(_buf_load(sr, sd[mi], soff=k)) >> (q16 * 8)) & 255
                    for mi in range_constexpr(mr)
                ]
                bb = [
                    _buf_load(wr, wd[j], 4, soff=k * 256, cm=2)
                    for j in range_constexpr(ni)
                ]
                sb = [
                    _buf_load(sw, swd[j], soff=(k // 2) * 64)
                    for j in range_constexpr(ni)
                ]
                return aa, sa, bb, sb

            acc = [[None] * ni for _ in range(mr)]
            ring = [load(k) for k in range_constexpr(pf)]
            for k in range_constexpr(6):
                if fx.const_expr(k + pf < 6):
                    ring.append(load(k + pf))
                aa, sa, bb, sb = ring.pop(0)
                for mi in range_constexpr(mr):
                    for j in range_constexpr(ni):
                        acc[mi][j] = _mfma(
                            aa[mi],
                            bb[j],
                            acc[mi][j],
                            sa[mi],
                            sb[j],
                            (k % 2) * 2 + j % 2,
                        )
            flat = _hold([acc[mi][j] for mi in range(mr) for j in range(ni)])
            _lds_rows_publish(base, flat, mr, ni, tn, wave, l16, q16)
            for rr in range_constexpr(bm // 8):
                row = rr * 8 + tx // 32
                packed = fx.Int32(IDS[mb * 16 + row])
                token, slot = packed & 0xFFFFFF, packed.shrui(fx.Int32(24))
                pair = (token < m).select(token * 4 + slot, fx.Int32(0))
                weight = fx.Float32(WT[pair])
                for c in range_constexpr(tn // 64):
                    col = tx % 32 * 2 + c * 64
                    v = Vec(lds_ld(base, (row * tn + col) * 4, T.vec(2, T.f32), 8))
                    pk = (v * weight).to(fx.BFloat16).bitcast(fx.Int32)[0]
                    if const_expr(sc1):
                        buffer_ops.buffer_store(
                            pk,
                            out,
                            ((token * 4 + slot) * H + nb * tn + col) // 2,
                            mask=token < m,
                            cache_modifier=SC1,
                        )
                    else:
                        _buf_store(
                            out,
                            ((token * 4 + slot) * H + nb * tn + col) // 2,
                            pk,
                            mask=token < m,
                        )

    return routed_tile


def _sentinel_fill(fid, P, S, m):
    """Reduce workgroup ``fid``'s (row, 2048 columns) of the slot rows ``P`` [m, 4, H] and shared rows ``S``
    [m, H] set to the 0xFFFF_FFFF sentinel (GEMM1's trailing workgroups, for the next launch's reduce).
    """
    tx = fx.thread_idx.x
    row, chunk = fid // SUM_WGS, fid % SUM_WGS
    col = chunk * SUM_COLS + tx * 8
    pr = buffer_ops.create_buffer_resource(
        P, max_size=False, num_records_bytes=m * 4 * H * 2
    )
    sr = buffer_ops.create_buffer_resource(
        S, max_size=False, num_records_bytes=m * H * 2
    )
    neg = Vec.filled(4, -1, fx.Int32)
    for k in range_constexpr(4):
        buffer_ops.buffer_store(neg, pr, ((row * 4 + k) * H + col) // 2)
    buffer_ops.buffer_store(neg, sr, (row * H + col) // 2)


@flyc.jit
def _slots_shared_sum(sid, P, S, O, IDS, m):
    """Reduce workgroup ``sid``: (row, 2048 columns) of ``O = bf16(sum_k fp32(P[row, k]) + fp32(S[row]))``
    once its operands are written, the slots summed in order 0..3 then the shared row, in fp32
    (``moe_slots_shared_reduce``'s bits). The payload is its own ready flag (the sentinel); a slot whose id is
    outside [0, E) (a dropped route: never written) is not waited for and adds zero. The wait is bounded (a lost
    write gives a wrong output, never a hung GPU)."""
    tx = fx.thread_idx.x
    row, chunk = sid // SUM_WGS, sid % SUM_WGS
    col = chunk * SUM_COLS + tx * 8
    pr = buffer_ops.create_buffer_resource(
        P, max_size=False, num_records_bytes=m * 4 * H * 2
    )
    sr = buffer_ops.create_buffer_resource(
        S, max_size=False, num_records_bytes=m * H * 2
    )
    out = buffer_ops.create_buffer_resource(
        O, max_size=False, num_records_bytes=m * H * 2
    )
    ir_ = buffer_ops.create_buffer_resource(
        IDS, max_size=False, num_records_bytes=m * 4 * 4
    )
    keep = []
    for k in range_constexpr(4):
        eid = fx.Int32(
            buffer_ops.buffer_load(ir_, row * 4 + k, vec_width=1, dtype=fx.Int32)
        )
        keep.append(((eid >= 0) & (eid < E)).select(fx.Int32(-1), fx.Int32(0)))

    def ld():
        vs = [
            buffer_ops.buffer_load(
                pr,
                ((row * 4 + k) * H + col) // 2,
                vec_width=4,
                dtype=fx.Int32,
                cache_modifier=SC1,
            )
            for k in range_constexpr(4)
        ]
        vs.append(
            buffer_ops.buffer_load(
                sr,
                (row * H + col) // 2,
                vec_width=4,
                dtype=fx.Int32,
                cache_modifier=SC1,
            )
        )
        return vs

    def ready(vs):
        ok = fx.Int32(1)
        for j in range_constexpr(5):
            vv = Vec(vs[j])
            for i in range_constexpr(4):
                pending = fx.Int32(vv[i]) == fx.Int32(-1)
                if const_expr(j < 4):
                    pending = pending & (keep[j] != fx.Int32(0))
                ok = pending.select(fx.Int32(0), ok)
        return ok

    # the loads that saw every operand written are the operands (loop-carried); one carried predicate
    results = ld()
    it = fx.Int32(0)
    got = ready(results)
    while got == 0:
        fx.rocdl.s_sleep(1)
        results = ld()
        it = it + 1
        got = (it >= fx.Int32(1 << 20)).select(fx.Int32(1), ready(results))
    acc = Vec.filled(8, 0.0, fx.Float32)
    for k in range_constexpr(4):
        acc = acc + (Vec(results[k]) & keep[k]).bitcast(fx.BFloat16).to(fx.Float32)
    sh = Vec(results[4]).bitcast(fx.BFloat16).to(fx.Float32)
    buffer_ops.buffer_store(
        (acc + sh).to(fx.BFloat16).bitcast(fx.Int32), out, (row * H + col) // 2
    )


# ---------------------------------------------------------------- launches


@functools.cache
def compile_gemm1_shared_first(
    *,
    pf=3,
    sh_bm=16,
    sh_kw=4,
    sh_pf=2,
    pairs=256,
    prio=None,
    fill=False,
):
    """Routed GEMM1 launch whose first ``nsh`` workgroups run the shared expert's MXFP8 gate/up tiles.

    Launch signature: ``(A, AS, W, WS, Q, S, IDS, EIDS, NV, A8, AS8, W8, WS8, Q8, S8, PF, SF, m, rows, nsh,
    stream)`` with ``A/AS`` the MXFP4 activations + e8m0 scales, ``W/WS`` the routed w13 + scales, ``Q/S`` the
    MXFP4 SwiGLU output rows + scales, ``(IDS, EIDS, NV)`` = (``topk_ids``, block->expert map and
    row table, both written here: no sort launch), ``prio`` the prologue issue priority of the routed waves,
    ``*8`` the shared expert's MXFP8 operands and ``PF / SF`` GEMM2's (m, 4, H) slot / (m, H) shared rows, which
    with ``fill`` ``3 * m`` trailing workgroups fill with the sentinel of GEMM2's in-launch reduce (unread
    otherwise). Grid = ``nsh + rows // bm * (I // 32)`` (+ ``3 * m`` with ``fill``).
    """
    assert sh_bm in (16, 32, 64) and sh_kw in (1, 2, 4)
    assert pairs in (64, 128, 256, 512)
    bm, tn = 16, 32  # the routed tile
    # shared workgroups use their exchange region; routed ones their exchange + routing slices
    sh_ex = 4 * (max(bm, sh_bm if sh_kw > 1 else 16) // 16) * 4 * 64 * 16
    lds = max(sh_ex, 4 * (bm // 16) * 4 * 64 * 16 + 4 * WAVE_BYTES)
    sh_name = (
        ("" if sh_bm == 16 else f"_bm{sh_bm}")
        + ("" if sh_kw == 4 else f"_kw{sh_kw}")
        + ("" if sh_pf == 2 else f"_pf{sh_pf}")
    )
    tier = f"_id_rows_p{pairs}"
    if prio is not None:
        tier += f"_prio{prio[0]}{prio[1]}"
    tier += "_w13split"
    name = f"aiter_moe_gemm1_a4w4_swiglu_quant_h6144_i768_bm{bm}_tn{tn}_kw4_pf{pf}{tier}_shared_a8w8{sh_name}_first"
    if fill:
        name += "_fill"
    sh_tile = compile_shared_gemm1(kw=sh_kw, pf=sh_pf, bm=sh_bm)
    routed_tile = compile_routed_gemm1_id_rows(pf=pf, pairs=pairs, prio=prio)

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        A: fx.Tensor,
        AS: fx.Tensor,
        W: fx.Tensor,
        WS: fx.Tensor,
        Q: fx.Tensor,
        S: fx.Tensor,
        IDS: fx.Tensor,
        EIDS: fx.Tensor,
        NV: fx.Tensor,
        A8: fx.Tensor,
        AS8: fx.Tensor,
        W8: fx.Tensor,
        WS8: fx.Tensor,
        Q8: fx.Tensor,
        S8: fx.Tensor,
        PF: fx.Tensor,
        SF: fx.Tensor,
        m: fx.Int32,
        rows: fx.Int32,
        nsh: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        if const_expr(fill):
            nrt = rows // bm * (I // tn)
            if bid < nsh:
                sh_tile(base, bid, A8, AS8, W8, WS8, Q8, S8, m)
            else:
                if bid < nsh + nrt:
                    routed_tile(
                        base, bid - nsh, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows
                    )
                else:
                    _sentinel_fill(bid - nsh - nrt, PF, SF, m)
        else:
            if bid < nsh:
                sh_tile(base, bid, A8, AS8, W8, WS8, Q8, S8, m)
            if bid >= nsh:
                routed_tile(base, bid - nsh, A, AS, W, WS, Q, S, IDS, EIDS, NV, m, rows)

    @flyc.jit
    def launch_gemm1_shared_first(
        A: fx.Tensor,
        AS: fx.Tensor,
        W: fx.Tensor,
        WS: fx.Tensor,
        Q: fx.Tensor,
        S: fx.Tensor,
        IDS: fx.Tensor,
        EIDS: fx.Tensor,
        NV: fx.Tensor,
        A8: fx.Tensor,
        AS8: fx.Tensor,
        W8: fx.Tensor,
        WS8: fx.Tensor,
        Q8: fx.Tensor,
        S8: fx.Tensor,
        PF: fx.Tensor,
        SF: fx.Tensor,
        m: fx.Int32,
        rows: fx.Int32,
        nsh: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            A,
            AS,
            W,
            WS,
            Q,
            S,
            IDS,
            EIDS,
            NV,
            A8,
            AS8,
            W8,
            WS8,
            Q8,
            S8,
            PF,
            SF,
            m,
            rows,
            nsh,
        ).launch(
            grid=(rows // bm * (I // tn) + nsh + (SUM_WGS * m if fill else 0), 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    launch_gemm1_shared_first.kernel_name = name
    return launch_gemm1_shared_first


@functools.cache
def compile_gemm2_shared_first(
    *, tn=256, bm=16, pf=2, sh_tn=256, sh_bm=16, fused=False
):
    """Routed GEMM2 launch whose first ``nsh`` workgroups run the shared expert's MXFP8 down tiles and, with
    ``fused``, whose last ``3 * m`` workgroups reduce the slot and shared rows to the layer's output as they are
    written.

    Launch signature: ``(A, AS, W, WS, OUT, IDS, WT, EIDS, A8, AS8, W8, WS8, OUT8, TK, FIN, m, rows, nsh,
    stream)``; ``OUT`` is (m, 4, H) BF16 slot rows (weighted), ``OUT8`` the shared expert's (m, H) BF16 (with
    ``fused`` both sentinel-filled by a ``fill`` GEMM1 launch); ``FIN`` the (m, H) BF16 sum (``fused`` only). ``IDS`` is GEMM1's published row table (its
    ``NV``), ``EIDS`` its block->expert map, ``WT`` the flat (token, slot) top-k weights and ``TK`` the topk ids.
    The reduce workgroups have the highest ids, so they are dispatched only after every tile they wait for.
    """
    assert bm == 16 and sh_bm in (16, 32, 64)
    sh_name = "" if sh_bm == 16 else f"_bm{sh_bm}"
    name = (
        f"aiter_moe_gemm2_a4w4{'' if fused else '_partials'}_h6144_i768_bm{bm}_tn{tn}_pf{pf}_id_rows_shared_a8w8"
        f"{sh_name}_tn{sh_tn}_first{'_sum' if fused else ''}"
    )
    sh_tile = compile_shared_gemm2(tn=sh_tn, bm=sh_bm, pf=2, sc1=fused)
    routed_tile = compile_routed_gemm2_id_rows(tn=tn, bm=bm, pf=pf, sc1=fused)
    lds = max(bm * tn * 4, sh_tile.lds_bytes)

    @fx.struct
    class Shared:
        raw: fx.Array[fx.Uint8, lds, 16]

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def kernel(
        A: fx.Tensor,
        AS: fx.Tensor,
        W: fx.Tensor,
        WS: fx.Tensor,
        OUT: fx.Tensor,
        IDS: fx.Tensor,
        WT: fx.Tensor,
        EIDS: fx.Tensor,
        A8: fx.Tensor,
        AS8: fx.Tensor,
        W8: fx.Tensor,
        WS8: fx.Tensor,
        OUT8: fx.Tensor,
        TK: fx.Tensor,
        FIN: fx.Tensor,
        m: fx.Int32,
        rows: fx.Int32,
        nsh: fx.Int32,
    ):
        smem = fx.SharedAllocator().allocate(Shared).peek()
        base = fx.Int32(fx.ptrtoint(smem.raw.ptr))
        bid = fx.Int32(fx.block_idx.x)
        if const_expr(fused):
            nrt = rows // bm * (H // tn)
            # one if / else chain: no role's stores lie on another role's path (keeps the block-table loads
            # scalar)
            if bid < nsh:
                sh_tile(base, bid, A8, AS8, W8, WS8, OUT8, m)
            else:
                if bid < nsh + nrt:
                    routed_tile(
                        base, bid - nsh, A, AS, W, WS, OUT, IDS, WT, EIDS, m, rows
                    )
                else:
                    _slots_shared_sum(bid - nsh - nrt, OUT, OUT8, FIN, TK, m)
        else:
            if bid < nsh:
                sh_tile(base, bid, A8, AS8, W8, WS8, OUT8, m)
            if bid >= nsh:
                routed_tile(base, bid - nsh, A, AS, W, WS, OUT, IDS, WT, EIDS, m, rows)

    @flyc.jit
    def launch_gemm2_shared_first(
        A: fx.Tensor,
        AS: fx.Tensor,
        W: fx.Tensor,
        WS: fx.Tensor,
        OUT: fx.Tensor,
        IDS: fx.Tensor,
        WT: fx.Tensor,
        EIDS: fx.Tensor,
        A8: fx.Tensor,
        AS8: fx.Tensor,
        W8: fx.Tensor,
        WS8: fx.Tensor,
        OUT8: fx.Tensor,
        TK: fx.Tensor,
        FIN: fx.Tensor,
        m: fx.Int32,
        rows: fx.Int32,
        nsh: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            A,
            AS,
            W,
            WS,
            OUT,
            IDS,
            WT,
            EIDS,
            A8,
            AS8,
            W8,
            WS8,
            OUT8,
            TK,
            FIN,
            m,
            rows,
            nsh,
        ).launch(
            grid=(rows // bm * (H // tn) + nsh + (SUM_WGS * m if fused else 0), 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    launch_gemm2_shared_first.kernel_name = name
    return launch_gemm2_shared_first
