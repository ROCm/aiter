# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gated DeltaNet chunked prefill on gfx950, fp32 or bf16 state pool: two launches.

With gc the in-chunk cumulative log decay, per 64-token chunk of a sequence and V head:

    A    = strict_tril(beta_t * k_t.k_j * exp(gc_t - gc_j))      [64, 64]
    vnew = (I + A)^-1 @ (beta * (v - exp(gc) * k @ S^T))         [64, V]
    o    = scale * (exp(gc) * q @ S^T + tril(q k^T * exp(gc_t - gc_j)) @ vnew)
    S    = exp(gc_last) * S + vnew^T @ (k * exp(gc_last - gc))

1. ``factors``, one workgroup per (chunk, K head), all chunks in parallel: k k^T and
   q k^T once for the V heads that share a K head, then per V head
   T = (I + A)^-1 diag(beta), P (the masked q k^T with its decays, scale and norms)
   and the per-token factors, bf16 and fp32 scratch in the order the walk's matrix
   operands take them.
2. ``walk``, one workgroup per (sequence, V head, BV-wide slice of V): the chunks in
   order, only state-dependent products left. 12 waves meet at 3 barriers a chunk:

       token waves (4)              state waves (4)          loaders (4)
       A: rhs = v - exp(gc) k S^T   loads                    rows of chunk
                                                             ch + RING - 1 to LDS
       B: q S^T; loads              vnew = T rhs
       C: o = q S^T + P vnew,       S update,                wait for the rows
          stored                    bf16 copy to LDS         of chunk ch + 1

   Token rows of k, q, v and the outputs are read and written whole: with adjacent
   lanes on different rows, as in the operands' order, a load took 3 to 4 times the
   clocks. So they change order in LDS, and waves that do nothing else fetch the rows,
   since a load that blocks stops its wave.
   With ``HAS_TRACK`` the state waves also store the state a sequence had before one
   chosen chunk, the snapshot a prefix cache keeps.

The state is fp32 throughout the walk. A bf16 pool changes only its load before the
first chunk and its store after the last one.

Lane conventions (wave of 64, c = lane % 16, gq = lane // 16) of the 16x16x32 bf16 MFMA:
A[c][8 gq + e], B[8 gq + e][c], accumulator C[4 gq + i][c]. A contraction over tokens
takes two 16-token blocks (b0, b1) with e < 4 the token 16 b0 + 4 gq + e and e >= 4 the
token 16 b1 + 4 gq + e - 4; both operands use that order, so the sum is unchanged.
"""

import functools
import math

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from aiter.aot.flydsl.aot_launch import aot_factory

from ..kernels_common import LOG2E
from .gdn_fused_prefill import (
    BT,
    F_BETA,
    F_EA,
    F_EB,
    F_EQ,
    FRAG,
    KD,
    L2NORM_EPS,
    N_A_TILES,
    OFF0,
    OFF1,
    ROW,
    VD,
    WAVE,
    _bf16,
    _diag_inverse,
    _exp2,
    _g_ld,
    _g_st,
    _lds_ld,
    _lds_ld_tr,
    _lds_st,
    _log2,
    _mfma16,
    _mfma32,
    _row_sum8,
    _rsq,
    _sel_by_wave,
    _sumsq_bf16x8,
    _vec,
    _wave_scan,
    _zeros4,
)

# Scratch per (chunk slot, V head): T and P, 4 token blocks x 2 block pairs x 64 lanes x
# 8 bf16 each.
TP_ELEMS = 8192
P_OFF = 4096
# Per-token factors, one row of 64 each: [exp(gc) rk, exp(gc_last - gc) rk,
# scale exp(gc) rq, exp(gc_last)], fp32.
FS_ELEMS = 4 * BT
# Factor rows a V head has in the factor pass's LDS: F_EA, F_EB, F_EQ and F_BETA. The
# single-launch kernel keeps 8, so its N_FAC does not fit here.
N_FAC = 4


def _view(tensor, base, records=None):
    """Buffer resource at element ``base``: 32-bit offsets from a 64-bit address."""
    view = fx.make_view(fx.get_iter(tensor) + base, fx.make_layout(1, 1))
    if records is None:
        return fx.get_iter(fx.rocdl.make_buffer_tensor(view))
    return fx.get_iter(fx.rocdl.make_buffer_tensor(view, num_records_bytes=records))


def _cat(a4, b4):
    return a4.shuffle(b4, [0, 1, 2, 3, 4, 5, 6, 7])


@aot_factory("gdn_two_pass_prefill")
@functools.lru_cache(maxsize=64)
def compile_gdn_two_pass_prefill(
    *,
    H: int,
    Hg: int,
    BV: int = 32,
    RING: int = 3,
    REMAP: bool = True,
    HAS_INIT_FLAG: bool = False,
    HAS_TRACK: bool = False,
    POOL_BF16: bool = False,
    TRACK_BF16: bool = False,
    SEQ_BITS: int = 0,
    scale: float = KD**-0.5,
):
    """Compile both launches; returns the @flyc.jit launcher.

    ``SEQ_BITS``: at least ceil(log2(sequences)), the depth of the factor pass's
    search of a chunk's sequence. ``RING``: chunks of inputs in LDS (loads run RING - 1
    ahead). ``REMAP``: consecutive workgroups go to the 8 XCDs in turn, so ids are
    remapped to give each XCD neighbouring slices and V heads, which read the same
    K heads.
    ``HAS_TRACK``: store the state before one chunk per sequence, that of sequence n
    in row n, or in row ``row_t[n]`` if ``has_rows``. With ``HAS_INIT_FLAG`` a zero
    entry of ``init_t`` starts that sequence from a zero state instead of its pool
    slot. ``POOL_BF16``, ``TRACK_BF16``: the pool and the snapshots are bf16, not fp32.
    """
    assert H % Hg == 0
    assert BV % 32 == 0 and VD % BV == 0 and RING >= 2
    NVB = BV // 16
    REP = H // Hg
    LOG2_SCALE = math.log2(scale)
    POOL_DT, TRACK_DT = (
        fx.BFloat16 if bf16 else fx.Float32 for bf16 in (POOL_BF16, TRACK_BF16)
    )
    TROW = BT + 8
    TAG = (
        f"h{H}_hg{Hg}_bv{BV}_w{RING}_r{int(REMAP)}_i{int(HAS_INIT_FLAG)}_n{SEQ_BITS}"
        + "_pbf16" * POOL_BF16
        + "_trk" * HAS_TRACK
        + "bf16" * TRACK_BF16
    )

    # ------------------------------------------------------------------ factors
    F_WAVES = 8

    @fx.struct
    class FactorLds:
        qk: fx.Array[fx.BFloat16, 2 * BT * ROW, 16]
        ap: fx.Array[fx.BFloat16, REP * N_A_TILES * FRAG, 16]
        td: fx.Array[fx.BFloat16, REP * 4 * FRAG, 16]
        fac: fx.Array[fx.Float32, REP * N_FAC * BT, 16]

    @flyc.kernel(name=f"gdn_prefill_factors_{TAG}")
    def factors_kernel(
        q_t: fx.Tensor,
        k_t: fx.Tensor,
        g_t: fx.Tensor,
        beta_t: fx.Tensor,
        cu_t: fx.Tensor,
        tp_t: fx.Tensor,
        fs_t: fx.Tensor,
        q_st: fx.Int32,
        k_st: fx.Int32,
        g_st: fx.Int32,
        b_st: fx.Int32,
        n_seq: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        # A scalar wave index keeps the per-wave selects and addresses in SGPRs.
        w = fx.Int32(rocdl.readfirstlane(T.i32, (tid // WAVE).ir_value()))
        wl = w % 4
        wh = w // 4
        lane = tid % WAVE
        c = lane % 16
        gq = lane // 16
        i_hg = fx.Int32(fx.block_idx.x)
        i_slot = fx.Int32(fx.block_idx.y)

        # Sequence n owns the slots from cu[n] // BT + n on: search the last n
        # whose first slot is <= i_slot.
        i_n = fx.Int32(0)
        for b in range_constexpr(SEQ_BITS - 1, -1, -1):
            cand = i_n + (1 << b)
            inside = cand < n_seq
            cand_c = inside.select(cand, fx.Int32(0))
            first = fx.Int32(cu_t[cand_c]) // BT + cand_c
            i_n = (inside & (first <= i_slot)).select(cand, i_n)
        bos = fx.Int32(cu_t[i_n])
        eos = fx.Int32(cu_t[i_n + 1])
        ch = i_slot - (bos // BT + i_n)
        L = eos - bos - ch * BT
        last_tok = (eos > 0).select(eos - 1, fx.Int32(0))

        q_it = _view(q_t, fx.Int64(i_hg) * KD)
        k_it = _view(k_t, fx.Int64(i_hg) * KD)
        g_it = _view(g_t, fx.Int64(i_hg) * REP)
        b_it = _view(beta_t, fx.Int64(i_hg) * REP)
        head0 = fx.Int64(i_slot) * H + fx.Int64(i_hg) * REP
        tp_it = _view(tp_t, head0 * TP_ELEMS)
        fs_it = _view(fs_t, head0 * FS_ELEMS)

        lds = fx.SharedAllocator().allocate(FactorLds).peek()
        p_qk = lds.qk.ptr
        p_ap = lds.ap.ptr
        p_td = lds.td.ptr
        p_f = lds.fac.ptr
        KB = BT * ROW

        def _fac4(r, row, tok):
            return _lds_ld(p_f, (r * N_FAC + row) * BT + tok, 4, fx.Float32)

        def _fac1(r, row, tok):
            return _lds_ld(p_f, (r * N_FAC + row) * BT + tok, 1, fx.Float32)[0]

        def _tok(t_local):
            t = bos + t_local
            return (t > last_tok).select(last_tok, t)

        # ---- Phase 0: q/k to LDS, norms, per-token factors ----
        r_row = tid // 8
        sub = tid % 8
        tq = _tok(ch * BT + r_row)
        tg = _tok(ch * BT + lane)
        # Rows past the sequence's end are zero, not only their factors: a NaN times
        # zero is NaN, and all idle chunks use the slot that is past all ends.
        row_ok = r_row < L
        zero8 = fx.Vector.filled(8, 0.0, fx.BFloat16)

        def _row8(it, st, m):
            row = _g_ld(it, tq * st + 8 * sub + 64 * m, 8, fx.BFloat16)
            return row_ok.select(fx.Vector(row), zero8)

        qr = [_row8(q_it, q_st, m) for m in range(2)]
        kr = [_row8(k_it, k_st, m) for m in range(2)]
        gvs = [_g_ld(g_it, tg * g_st + r, 1, fx.Float32)[0] for r in range(REP)]
        bvs = [_g_ld(b_it, tg * b_st + r, 1, fx.Float32)[0] for r in range(REP)]
        for m in range_constexpr(2):
            _lds_st(p_qk, r_row * ROW + 8 * sub + 64 * m, qr[m], 8, fx.BFloat16)
            _lds_st(p_qk, KB + r_row * ROW + 8 * sub + 64 * m, kr[m], 8, fx.BFloat16)
        ssq = _sumsq_bf16x8(qr[1], _sumsq_bf16x8(qr[0], fx.Float32(0.0)))
        ssk = _sumsq_bf16x8(kr[1], _sumsq_bf16x8(kr[0], fx.Float32(0.0)))
        rq = row_ok.select(_rsq(_row_sum8(ssq) + L2NORM_EPS), fx.Float32(0.0))
        rk = row_ok.select(_rsq(_row_sum8(ssk) + L2NORM_EPS), fx.Float32(0.0))
        log_rk = _log2(rk)
        log_rq = _log2(rq) + LOG2_SCALE
        tok_ok = lane < L
        src = r_row % WAVE
        rows = []
        for r in range_constexpr(REP):
            gv = tok_ok.select(gvs[r], fx.Float32(0.0))
            bv = tok_ok.select(bvs[r], fx.Float32(0.0))
            gl = _wave_scan(gv) * LOG2E
            gl_last = fx.Float32(rocdl.readlane(T.f32, gl.ir_value(), BT - 1))
            gl_r = gpu.shuffle_idx(gl, src, WAVE)
            beta_r = gpu.shuffle_idx(bv, src, WAVE)
            eg_r = _exp2(gl_r)
            rows.append(
                (
                    (
                        gl_r + _log2(beta_r) + log_rk,
                        gl_r - log_rk,
                        gl_r + log_rq,
                        beta_r,
                    ),
                    (
                        eg_r * rk,
                        _exp2(gl_last - gl_r) * rk,
                        eg_r * rq * scale,
                        _exp2(gl_last),
                    ),
                )
            )
        if sub == 0:
            for r in range_constexpr(REP):
                for fi in range_constexpr(N_FAC):
                    _lds_st(
                        p_f,
                        (r * N_FAC + fi) * BT + r_row,
                        _vec([rows[r][0][fi]]),
                        1,
                        fx.Float32,
                    )
                for fi in range_constexpr(4):
                    _g_st(
                        fs_it,
                        r * FS_ELEMS + fi * BT + r_row,
                        _vec([rows[r][1][fi]]),
                        1,
                        fx.Float32,
                    )
        gpu.barrier()

        ident = _vec(
            [
                ((4 * gq + i) == c).select(fx.Float32(1.0), fx.Float32(0.0))
                for i in range(4)
            ]
        )

        def _mm_k4(a_row, b_row):
            """Raw 16x16 tile sum_k A[a_row + c][k] * B[b_row + c][k] over K."""
            acc = _zeros4()
            for s_ in range_constexpr(4):
                acc = _mfma32(
                    _lds_ld(p_qk, a_row + 32 * s_, 8, fx.BFloat16),
                    _lds_ld(p_qk, b_row + 32 * s_, 8, fx.BFloat16),
                    acc,
                )
            return acc

        def _a_tile(ra, rb):
            acc = _mm_k4(
                KB + (16 * ra + c) * ROW + 8 * gq, KB + (16 * rb + c) * ROW + 8 * gq
            )
            for r in range_constexpr(REP):
                ea4 = _fac4(r, F_EA, 16 * ra + 4 * gq)
                eb = _fac1(r, F_EB, 16 * rb + c)
                _lds_st(
                    p_ap,
                    (r * N_A_TILES + ra * (ra - 1) // 2 + rb) * FRAG + lane * 4,
                    _bf16(_vec([acc[i] * _exp2(ea4[i] - eb) for i in range(4)])),
                    4,
                    fx.BFloat16,
                )

        def _p_pair(a, p):
            """P^T[j][t], t-block a, j-blocks (2p, 2p + 1), zero where j > t."""
            accs = [
                _mm_k4(
                    KB + (16 * (2 * p + h) + c) * ROW + 8 * gq,
                    (16 * a + c) * ROW + 8 * gq,
                )
                for h in range(2)
            ]
            for r in range_constexpr(REP):
                eq = _fac1(r, F_EQ, 16 * a + c)
                halves = []
                for h in range_constexpr(2):
                    eb4 = _fac4(r, F_EB, 16 * (2 * p + h) + 4 * gq)
                    halves.append(
                        _bf16(
                            _vec(
                                [
                                    (
                                        (16 * (2 * p + h) + 4 * gq + i) <= (16 * a + c)
                                    ).select(
                                        accs[h][i] * _exp2(eq - eb4[i]), fx.Float32(0.0)
                                    )
                                    for i in range(4)
                                ]
                            )
                        )
                    )
                _g_st(
                    tp_it,
                    r * TP_ELEMS + P_OFF + a * 1024 + p * 512 + lane * 8,
                    _cat(halves[0], halves[1]),
                    8,
                    fx.BFloat16,
                )

        # ---- Phase 1: group 0 diagonal of (I + A)^-1; group 1 off-diagonal A, P ----
        if wh == 0:
            twc = 16 * wl + c
            tw4 = 16 * wl + 4 * gq
            k_row = KB + twc * ROW + 8 * gq
            kk = _zeros4()
            for s_ in range_constexpr(4):
                ka = _lds_ld(p_qk, k_row + 32 * s_, 8, fx.BFloat16)
                kk = _mfma32(ka, ka, kk)
            for r in range_constexpr(REP):
                ea4w = _fac4(r, F_EA, tw4)
                eb4w = _fac4(r, F_EB, tw4)
                ea_c = _fac1(r, F_EA, twc)
                eb_c = _fac1(r, F_EB, twc)
                ab_l = []
                aa_l = []
                for i in range_constexpr(4):
                    r_i = 4 * gq + i
                    ab_l.append(
                        (r_i > c).select(kk[i] * _exp2(ea4w[i] - eb_c), fx.Float32(0.0))
                    )
                    aa_l.append(
                        (c > r_i).select(kk[i] * _exp2(ea_c - eb4w[i]), fx.Float32(0.0))
                    )
                tdiag = _diag_inverse(_vec(aa_l), _vec(ab_l), ident)
                _lds_st(
                    p_td, (r * 4 + wl) * FRAG + lane * 4, _bf16(tdiag), 4, fx.BFloat16
                )
        else:
            _a_tile(
                _sel_by_wave(wl, [t[0] for t in OFF0]),
                _sel_by_wave(wl, [t[1] for t in OFF0]),
            )
            if wl < 2:
                _a_tile(
                    _sel_by_wave(wl, [t[0] for t in OFF1]),
                    _sel_by_wave(wl, [t[1] for t in OFF1]),
                )
            _p_pair(wl, 0)
            if wl >= 2:
                _p_pair(wl, 1)
        gpu.barrier()

        # ---- Phase 2: group 0 row block wl of (I + A)^-1, times its columns' beta ----
        if wh == 0:
            for r in range_constexpr(REP):
                p_apr = p_ap + r * N_A_TILES * FRAG
                p_tdr = p_td + r * 4 * FRAG
                zw = _vec(
                    [
                        _lds_ld(
                            p_tdr,
                            wl * FRAG + (c // 4) * 64 + (4 * gq + e) * 4 + c % 4,
                            1,
                            fx.BFloat16,
                        )[0].to(fx.Float32)
                        for e in range(4)
                    ]
                )
                z = [None] * 4
                z[3] = _vec(
                    [(wl == 3).select(zw[i], fx.Float32(0.0)) for i in range(4)]
                )
                for j in range_constexpr(2, -1, -1):
                    y = _zeros4()
                    for kb in range_constexpr(j + 1, 4):
                        a_frag = _lds_ld(
                            p_apr,
                            (kb * (kb - 1) // 2 + j) * FRAG + lane * 4,
                            4,
                            fx.BFloat16,
                        )
                        y = _mfma16(a_frag, _bf16(z[kb]), y)
                    td_frag = _lds_ld(p_tdr, j * FRAG + lane * 4, 4, fx.BFloat16)
                    zc = _mfma16(td_frag, _bf16(y), _zeros4())
                    z[j] = _vec(
                        [
                            (wl > j).select(
                                -zc[i], (wl == j).select(zw[i], fx.Float32(0.0))
                            )
                            for i in range(4)
                        ]
                    )
                zb = [_bf16(z[j] * _fac4(r, F_BETA, 16 * j + 4 * gq)) for j in range(4)]
                off = r * TP_ELEMS + wl * 1024 + lane * 8
                _g_st(tp_it, off, _cat(zb[0], zb[1]), 8, fx.BFloat16)
                if wl >= 2:
                    _g_st(tp_it, off + 512, _cat(zb[2], zb[3]), 8, fx.BFloat16)

    # --------------------------------------------------------------------- walk
    # Waves: 4 token waves, 4 state waves, 4 loaders.
    W_WAVES = 12
    TILE = BT * KD
    V_TILE = BT * BV
    OROW = BV + 8
    N_DMA = 8 + V_TILE // 2048

    @fx.struct
    class WalkLds:
        # Rings of RING chunks, filled directly from memory: [token][K] rows whose
        # 16-byte pieces are rotated by the row (piece p of row r in slot
        # (p + r) % 16, against bank conflicts), [token][V] and factors.
        k: fx.Array[fx.BFloat16, RING * TILE, 16]
        q: fx.Array[fx.BFloat16, RING * TILE, 16]
        v: fx.Array[fx.BFloat16, RING * V_TILE, 16]
        fs: fx.Array[fx.Float32, RING * FS_ELEMS, 16]
        s: fx.Array[fx.BFloat16, BV * ROW, 16]
        # [V][token], so that a lane's 4 consecutive tokens are written and read
        # without a transpose.
        rhs: fx.Array[fx.BFloat16, BV * TROW, 16]
        vn: fx.Array[fx.BFloat16, BV * TROW, 16]
        vd: fx.Array[fx.BFloat16, BV * TROW, 16]
        # [token][V] outputs, each wave its own rows.
        o: fx.Array[fx.BFloat16, BT * OROW, 16]

    @flyc.kernel(name=f"gdn_prefill_walk_{TAG}")
    def walk_kernel(
        q_t: fx.Tensor,
        k_t: fx.Tensor,
        v_t: fx.Tensor,
        tp_t: fx.Tensor,
        fs_t: fx.Tensor,
        cu_t: fx.Tensor,
        idx_t: fx.Tensor,
        pool_t: fx.Tensor,
        o_t: fx.Tensor,
        init_t: fx.Tensor,
        q_st: fx.Int32,
        k_st: fx.Int32,
        v_st: fx.Int32,
        n_wg: fx.Int32,
        n_slots: fx.Int32,
        trk_t: fx.Tensor,
        trs_t: fx.Tensor,
        row_t: fx.Tensor,
        has_rows: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        # A scalar wave index keeps the per-wave selects and addresses in SGPRs.
        w = fx.Int32(rocdl.readfirstlane(T.i32, (tid // WAVE).ir_value()))
        wl = w % 4
        lane = tid % WAVE
        c = lane % 16
        gq = lane // 16
        g_id = fx.Int32(fx.block_idx.x)
        if const_expr(REMAP):
            g_id = (g_id % 8) * (n_wg // 8) + g_id // 8
        i_v = g_id % (VD // BV)
        i_nh = g_id // (VD // BV)
        i_n = i_nh // H
        i_h = i_nh % H
        i_hg = i_h // REP

        bos = fx.Int32(cu_t[i_n])
        eos = fx.Int32(cu_t[i_n + 1])
        T_local = eos - bos
        NT = (T_local + (BT - 1)) // BT
        # A padding sequence (slot < 0) walks no chunk and stores nothing.
        slot_in = fx.Int32(idx_t[i_n])
        NT = (slot_in < 0).select(fx.Int32(0), NT)
        slot = (slot_in < 0).select(fx.Int32(0), slot_in)
        # Rows past the sequence's end are its last token, not the next sequence's: a NaN
        # there would reach this state through its zero factors.
        last_tok = (eos > 0).select(eos - 1, fx.Int32(0))
        # Chunks past the sequence's end take the last slot, whose factors leave the
        # state unchanged.
        slot0 = bos // BT + i_n
        idle_ch = n_slots - 1 - slot0

        q_it = _view(q_t, fx.Int64(i_hg) * KD)
        k_it = _view(k_t, fx.Int64(i_hg) * KD)
        v_it = _view(v_t, fx.Int64(i_h) * VD + fx.Int64(i_v) * BV)
        head0 = fx.Int64(slot0) * H + fx.Int64(i_h)
        tp_it = _view(tp_t, head0 * TP_ELEMS)
        fs_it = _view(fs_t, head0 * FS_ELEMS)
        pool_it = _view(
            pool_t,
            (fx.Int64(slot) * H + fx.Int64(i_h)) * (VD * KD)
            + fx.Int64(i_v) * (BV * KD),
        )
        # The last chunk's rows past the sequence's end belong to the next one:
        # num_records drops them.
        o_it = _view(
            o_t,
            (fx.Int64(bos) * H + fx.Int64(i_h)) * VD + fx.Int64(i_v) * BV,
            fx.Int64(T_local) * (H * VD * 2),
        )

        lds = fx.SharedAllocator().allocate(WalkLds).peek()
        p_k = lds.k.ptr
        p_q = lds.q.ptr
        p_v = lds.v.ptr
        p_f = lds.fs.ptr
        p_s = lds.s.ptr
        p_rhs = lds.rhs.ptr
        p_vn = lds.vn.ptr
        p_vd = lds.vd.ptr
        p_o = lds.o.ptr
        twc = 16 * wl + c
        two = wl >= 2
        zero8 = fx.Vector.filled(8, 0.0, fx.BFloat16)

        def _slot_of(chunk):
            return (chunk < NT).select(chunk, idle_ch)

        def _factor_pairs(chunk, base):
            off = _slot_of(chunk) * (H * TP_ELEMS) + base + wl * 1024 + lane * 8
            return [_g_ld(tp_it, off + 512 * p, 8, fx.BFloat16) for p in range(2)]

        def _rows(ptr, ring):
            """Token rows 16 wl + c of a k or q tile, K in operand order."""
            return [
                _lds_ld(
                    ptr,
                    ring * TILE + twc * KD + ((4 * s + gq + c) % 16) * 8,
                    8,
                    fx.BFloat16,
                )
                for s in range(4)
            ]

        def _k_columns(ring, fb, p):
            """K columns 16 fb + c of a k tile over the token blocks (2p, 2p + 1)."""
            row = 4 * gq + c // 4
            piece = ((2 * fb + (c % 4) // 2 + row) % 16) * 8 + 4 * (c % 2)
            off = ring * TILE + (32 * p + row) * KD + piece
            return _cat(_lds_ld_tr(p_k, off), _lds_ld_tr(p_k, off + 16 * KD))

        def _s_copy(vb):
            """V rows 16 vb + c of the state copy, all 128 K."""
            return [
                _lds_ld(p_s, (16 * vb + c) * ROW + 8 * gq + 32 * s, 8, fx.BFloat16)
                for s in range(4)
            ]

        def _s_off(fb, vb):
            return (16 * vb + c) * KD + 16 * fb + 4 * gq

        def _s_lds(fb, vb):
            return (16 * vb + c) * ROW + 16 * fb + 4 * gq

        def _vt(vb, block):
            """[V][token] tile: V row 16 vb + c, tokens 16 block + 4 gq + 0..3."""
            return (16 * vb + c) * TROW + 16 * block + 4 * gq

        def _vt_pair(ptr, vb, p):
            return _cat(
                _lds_ld(ptr, _vt(vb, 2 * p), 4, fx.BFloat16),
                _lds_ld(ptr, _vt(vb, 2 * p + 1), 4, fx.BFloat16),
            )

        def _factor4(ring, f):
            """Factor f of tokens 16 wl + 4 gq + 0..3."""
            return _lds_ld(
                p_f, ring * FS_ELEMS + f * BT + 16 * wl + 4 * gq, 4, fx.Float32
            )

        def _dma(it, off, ptr, n, dt):
            """16 bytes a lane from memory to LDS, lane l's to ``ptr`` + 16 l bytes."""
            src = fx.make_view(it + off, fx.make_layout(n, 1))
            dst = fx.make_view(ptr, fx.make_layout(n, 1))
            fx.copy(fx.make_copy_atom(fx.rocdl.BufferCopyLDS128b(), dt), src, dst)

        def _tok(chunk, row):
            t = bos + chunk * BT + row
            return (t > last_tok).select(last_tok, t)

        def _copy_factors(chunk, ring):
            _dma(
                fs_it,
                _slot_of(chunk) * (H * FS_ELEMS) + lane * 4,
                p_f + ring * FS_ELEMS,
                4,
                fx.Float32,
            )

        def _copy_rows(chunk, ring):
            """Token rows [16 wl, 16 wl + 16) of k, q and v."""
            for m in range_constexpr(4):
                row = 16 * wl + 4 * m + gq
                piece = ((c - row) % 16 + 16) % 16
                t = _tok(chunk, row)
                dst = ring * TILE + (16 * wl + 4 * m) * KD
                _dma(k_it, t * k_st + 8 * piece, p_k + dst, 8, fx.BFloat16)
                _dma(q_it, t * q_st + 8 * piece, p_q + dst, 8, fx.BFloat16)
            lpr = BV // 8
            for m in range_constexpr(N_DMA - 8):
                row = 16 * wl + (64 // lpr) * m + lane // lpr
                dst = ring * V_TILE + (16 * wl + (64 // lpr) * m) * BV
                _dma(
                    v_it,
                    _tok(chunk, row) * v_st + 8 * (lane % lpr),
                    p_v + dst,
                    8,
                    fx.BFloat16,
                )

        n_iter = fx.Int64((NT + (RING - 1)) // RING)

        if w < 4:
            # ==== token waves: wave wl has tokens [16 wl, 16 wl + 16), all V columns
            p0 = []
            for d in range_constexpr(RING - 1):
                p0 = p0 + _factor_pairs(fx.Int32(d), P_OFF)
            gpu.barrier()
            for i_t, state in range(fx.Int64(0), n_iter, fx.Int64(1), init=p0):
                pq = [state[j] for j in range(2 * (RING - 1))]
                for u in range_constexpr(RING):
                    ch = fx.Int32(i_t) * RING + u
                    pp = [fx.Vector(pq[0]), two.select(fx.Vector(pq[1]), zero8)]

                    # ---- A: rhs = v - exp(gc) rk * k S^T ----
                    sb = [_s_copy(vb) for vb in range(NVB)]
                    kr = _rows(p_k, u)
                    f_ks = _factor4(u, 0)
                    v_row = (16 * wl + 4 * gq + c // 4) * BV + 4 * (c % 4)
                    vr = [
                        _lds_ld_tr(p_v, u * V_TILE + v_row + 16 * vb)
                        for vb in range(NVB)
                    ]
                    for vb in range_constexpr(NVB):
                        acc = _zeros4()
                        for s_ in range_constexpr(4):
                            acc = _mfma32(kr[s_], sb[vb][s_], acc)
                        _lds_st(
                            p_rhs,
                            _vt(vb, wl),
                            _bf16(vr[vb].to(fx.Float32) - acc * f_ks),
                            4,
                            fx.BFloat16,
                        )
                    gpu.barrier()

                    # ---- B: o^T = scale exp(gc) rq * S q^T; loads ----
                    qr = _rows(p_q, u)
                    f_o = _lds_ld(p_f, u * FS_ELEMS + 2 * BT + twc, 1, fx.Float32)[0]
                    pq = pq[2:] + _factor_pairs(ch + (RING - 1), P_OFF)
                    o_acc = []
                    for vb in range_constexpr(NVB):
                        acc = _zeros4()
                        for s_ in range_constexpr(4):
                            acc = _mfma32(sb[vb][s_], qr[s_], acc)
                        o_acc.append(acc * f_o)
                    gpu.barrier()

                    # ---- C: o^T += vnew^T P^T; 4 adjacent lanes store 64 bytes ----
                    vn2 = [
                        [_vt_pair(p_vn, vb, p) for p in range(2)] for vb in range(NVB)
                    ]
                    for vb in range_constexpr(NVB):
                        acc = _mfma32(vn2[vb][0], pp[0], o_acc[vb])
                        acc = _mfma32(vn2[vb][1], pp[1], acc)
                        _lds_st(
                            p_o,
                            twc * OROW + 16 * vb + 4 * gq,
                            _bf16(acc),
                            4,
                            fx.BFloat16,
                        )
                    r4 = 16 * wl + lane // 4
                    x4 = 8 * (lane % 4)
                    for m in range_constexpr(BV // 32):
                        row8 = _lds_ld(p_o, r4 * OROW + 32 * m + x4, 8, fx.BFloat16)
                        _g_st(
                            o_it,
                            (ch * BT + r4) * (H * VD) + 32 * m + x4,
                            row8,
                            8,
                            fx.BFloat16,
                        )
                    gpu.barrier()
                results = yield pq
        elif w < 8:
            # ==== state waves: wave wl has K rows [32 wl, 32 wl + 32), all V columns
            N_S = 2 * NVB
            s0 = [
                _g_ld(pool_it, _s_off(2 * wl + j, vb), 4, POOL_DT).to(fx.Float32)
                for j in range(2)
                for vb in range(NVB)
            ]
            if const_expr(HAS_TRACK):
                # The last loop iteration runs past the sequence's NT chunks, so an
                # index from NT on must match none, nor one with a negative row.
                trk_in = fx.Int32(trk_t[i_n])
                row = (has_rows != 0).select(fx.Int32(row_t[i_n]), i_n)
                trk = ((trk_in < NT) & (row >= 0)).select(trk_in, fx.Int32(-1))
                trs_it = _view(
                    trs_t,
                    (fx.Int64(row) * H + fx.Int64(i_h)) * (VD * KD)
                    + fx.Int64(i_v) * (BV * KD),
                )
            if const_expr(HAS_INIT_FLAG):
                # Select rather than scale: a fresh slot may hold NaN or Inf.
                has_init = fx.Int32(init_t[i_n]) != 0
                s0 = [
                    _vec([has_init.select(s[i], fx.Float32(0.0)) for i in range(4)])
                    for s in s0
                ]
            t0 = []
            for d in range_constexpr(RING - 1):
                t0 = t0 + _factor_pairs(fx.Int32(d), 0)
            for j in range_constexpr(2):
                for vb in range_constexpr(NVB):
                    _lds_st(
                        p_s,
                        _s_lds(2 * wl + j, vb),
                        _bf16(s0[j * NVB + vb]),
                        4,
                        fx.BFloat16,
                    )
            gpu.barrier()
            for i_t, state in range(fx.Int64(0), n_iter, fx.Int64(1), init=s0 + t0):
                S = [fx.Vector(state[j]) for j in range(N_S)]
                tq = [state[N_S + j] for j in range(2 * (RING - 1))]
                for u in range_constexpr(RING):
                    ch = fx.Int32(i_t) * RING + u
                    tp = [fx.Vector(tq[0]), two.select(fx.Vector(tq[1]), zero8)]
                    if const_expr(HAS_TRACK):
                        is_tracked = ch == trk
                        if is_tracked:
                            for j in range_constexpr(2):
                                for vb in range_constexpr(NVB):
                                    _g_st(
                                        trs_it,
                                        _s_off(2 * wl + j, vb),
                                        S[j * NVB + vb].to(TRACK_DT),
                                        4,
                                        TRACK_DT,
                                    )

                    # ---- A: loads ----
                    tq = tq[2:] + _factor_pairs(ch + (RING - 1), 0)
                    gpu.barrier()

                    # ---- B: vnew = T rhs ----
                    rb = [
                        [_vt_pair(p_rhs, vb, p) for p in range(2)] for vb in range(NVB)
                    ]
                    f_vd = _factor4(u, 1)
                    for vb in range_constexpr(NVB):
                        vn = _mfma32(tp[0], rb[vb][0], _zeros4())
                        vn = _mfma32(tp[1], rb[vb][1], vn)
                        _lds_st(p_vd, _vt(vb, wl), _bf16(vn * f_vd), 4, fx.BFloat16)
                        _lds_st(p_vn, _vt(vb, wl), _bf16(vn), 4, fx.BFloat16)
                    gpu.barrier()

                    # ---- C: S^T = exp(gc_last) S^T + k^T vd ----
                    f_last = _lds_ld(p_f, u * FS_ELEMS + 3 * BT + twc, 1, fx.Float32)[0]
                    vd = [
                        [_vt_pair(p_vd, vb, p) for p in range(2)] for vb in range(NVB)
                    ]
                    new_s = []
                    for j in range_constexpr(2):
                        kt = [_k_columns(u, 2 * wl + j, p) for p in range(2)]
                        for vb in range_constexpr(NVB):
                            acc = S[j * NVB + vb] * f_last
                            for p in range_constexpr(2):
                                acc = _mfma32(kt[p], vd[vb][p], acc)
                            new_s.append(acc)
                            _lds_st(
                                p_s, _s_lds(2 * wl + j, vb), _bf16(acc), 4, fx.BFloat16
                            )
                    S = new_s
                    gpu.barrier()
                results = yield S + tq
            if slot_in >= 0:
                for j in range_constexpr(2):
                    for vb in range_constexpr(NVB):
                        _g_st(
                            pool_it,
                            _s_off(2 * wl + j, vb),
                            fx.Vector(results[j * NVB + vb]).to(POOL_DT),
                            4,
                            POOL_DT,
                        )
        else:
            # ==== loaders: wave wl copies the token rows [16 wl, 16 wl + 16)
            # A wave's only vector memory operations are its copies to LDS, N_DMA a
            # chunk (one more in wave 0, issued first), so vmcnt(N_DMA) waits for every
            # chunk but the last one issued. s_barrier is bare: gpu.barrier would wait
            # for all copies, and two in a row would be folded into one.
            for d in range_constexpr(RING - 1):
                if wl == 0:
                    _copy_factors(fx.Int32(d), d)
                _copy_rows(fx.Int32(d), d)
            rocdl.s_waitcnt(vmcnt=N_DMA * (RING - 2))
            rocdl.s_barrier()
            for i_t, state in range(
                fx.Int64(0), n_iter, fx.Int64(1), init=[fx.Int32(0), fx.Int32(0)]
            ):
                for u in range_constexpr(RING):
                    ch = fx.Int32(i_t) * RING + u
                    if wl == 0:
                        _copy_factors(ch + (RING - 1), (u + RING - 1) % RING)
                    _copy_rows(ch + (RING - 1), (u + RING - 1) % RING)
                    rocdl.s_barrier()
                    rocdl.s_barrier()
                    rocdl.s_waitcnt(vmcnt=N_DMA * (RING - 2))
                    rocdl.s_barrier()
                results = yield [state[0], state[1]]

    @flyc.jit
    def launch(
        q_t: fx.Tensor,
        k_t: fx.Tensor,
        v_t: fx.Tensor,
        g_t: fx.Tensor,
        beta_t: fx.Tensor,
        cu_t: fx.Tensor,
        idx_t: fx.Tensor,
        pool_t: fx.Tensor,
        o_t: fx.Tensor,
        init_t: fx.Tensor,
        tp_t: fx.Tensor,
        fs_t: fx.Tensor,
        q_st: fx.Int32,
        k_st: fx.Int32,
        v_st: fx.Int32,
        g_st: fx.Int32,
        b_st: fx.Int32,
        n_seq: fx.Int32,
        n_slots: fx.Int32,
        n_wg: fx.Int32,
        trk_t: fx.Tensor,
        trs_t: fx.Tensor,
        row_t: fx.Tensor,
        has_rows: fx.Int32,
        stream: fx.Stream,
    ):
        factors_kernel(
            q_t,
            k_t,
            g_t,
            beta_t,
            cu_t,
            tp_t,
            fs_t,
            q_st,
            k_st,
            g_st,
            b_st,
            n_seq,
        ).launch(grid=(Hg, n_slots, 1), block=(F_WAVES * WAVE, 1, 1), stream=stream)
        walk_kernel(
            q_t,
            k_t,
            v_t,
            tp_t,
            fs_t,
            cu_t,
            idx_t,
            pool_t,
            o_t,
            init_t,
            q_st,
            k_st,
            v_st,
            n_wg,
            n_slots,
            trk_t,
            trs_t,
            row_t,
            has_rows,
        ).launch(grid=(n_wg, 1, 1), block=(W_WAVES * WAVE, 1, 1), stream=stream)

    return launch


__all__ = ["compile_gdn_two_pass_prefill"]
