# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250 DSA decode top-k: rows split over blocks; a shared sample threshold, filtered candidates, last block selects."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.standard import _sum_combine

from .topk_prefill import _chain, _hist_add, _pick, _wred, _wscan_ex

LOG_NB = gl.constexpr(11)  # histogram bins: 2 ** LOG_NB, linear over a key range
Z_SIGMA = gl.constexpr(
    4.5
)  # sample rank margin in deviations (Z_SIGMA_FEW below FEW_RANK expected samples)
Z_SIGMA_FEW = gl.constexpr(6.0)
FEW_RANK = gl.constexpr(48.0)
_INT_MAX = gl.constexpr(0x7FFFFFFF)


@gluon.jit
def _key(x):
    """Bijective order key: -0 < +0, every NaN the largest key."""
    b = x.to(gl.uint32, bitcast=True)
    k = b ^ (
        (b.to(gl.int32, bitcast=True) >> 31).to(gl.uint32, bitcast=True) | 0x80000000
    )
    return gl.where((b & 0x7FFFFFFF) > 0x7F800000, 0xFFFFFFFF, k)


@gluon.jit
def _select(k, valid, need, lo, hi, hist, sm, LEVELS: gl.constexpr = 3):
    """need-th largest of k[valid] (all in [lo, hi]) -> (key T, how many entries equal to T are taken, _INT_MAX: all)."""
    neq = need * 0 + _INT_MAX
    done = need * 0
    for lvl in gl.static_range(LEVELS):
        if done == 0:
            # power-of-two bins over [lo, hi]: shift by (bit length of hi - lo) - LOG_NB, from the float exponent
            e = (
                ((hi - lo) >> 1).to(gl.int32).to(gl.float32).to(gl.int32, bitcast=True)
                >> 23
            ) - 125
            s = gl.maximum(e - LOG_NB, 0)
            m = valid & (k >= lo) & (k <= hi)
            d = ((k - lo) >> s).to(gl.int32)
            # a lane's entries in its first entry's bin add with one atomic (wide ties: few same-bin atomics)
            W: gl.constexpr = gl.num_warps()
            E: gl.constexpr = d.shape[0] // (32 * W)
            B2: gl.constexpr = gl.BlockedLayout([1, E], [32, 1], [W, 1], [1, 0])
            d2 = gl.convert_layout(gl.reshape(d, [32 * W, E]), B2, assert_trivial=True)
            m2 = gl.convert_layout(gl.reshape(m, [32 * W, E]), B2, assert_trivial=True)
            c2 = gl.arange(0, E, layout=gl.SliceLayout(0, B2))[None, :]
            _hist_add(hist, d2, m2, (c2 == 0) & (d2 >= -1))
            b, above, cnt = _pick(sm[0], need, sm[1], sm[2], gl.num_warps())
            need = need - above
            lo = lo + (b.to(gl.uint32) << s)
            top = lo + ((1 << s) - 1).to(gl.uint32)
            hi = gl.minimum(hi, gl.where(top < lo, ~(lo * 0), top))
            if cnt == need:
                done = need * 0 + 1
            elif s == 0:
                done = need * 0 + 1
                neq = need
    return lo, neq


@gluon.jit
def _kth(k, valid, need, lo, hist, sm, LEVELS: gl.constexpr = 3):
    """need-th largest of k[valid] (all >= lo) via _select over [lo, max]."""
    return _select(
        k, valid, need, lo, gl.max(gl.where(valid, k, 0), axis=0), hist, sm, LEVELS
    )


@gluon.jit
def _count_below(arr, x, N: gl.constexpr, STRICT: gl.constexpr):
    """#entries of the sorted LDS array arr[N] (N a power of two) that are < x (STRICT) or <= x."""
    pos = x * 0
    STEPS: gl.constexpr = N.bit_length() - 1
    for s in gl.static_range(STEPS):
        probe = pos + (N >> (s + 1))
        v = arr.gather(probe - 1, 0)
        if STRICT:
            pos = gl.where(v < x, probe, pos)
        else:
            pos = gl.where(v <= x, probe, pos)
    v = arr.gather(pos, 0)
    if STRICT:
        pos = gl.where(v < x, pos + 1, pos)
    else:
        pos = gl.where(v <= x, pos + 1, pos)
    return pos


@gluon.jit
def _prefix_packed(c, scr):
    """Exclusive prefix sums of c (two packed 16-bit counts an entry) in index order: registers, one barrier."""
    W: gl.constexpr = gl.num_warps()
    ROWS: gl.constexpr = 32 * W
    N: gl.constexpr = c.shape[0]
    V: gl.constexpr = N // ROWS
    LP: gl.constexpr = gl.BlockedLayout([1, V], [32, 1], [W, 1], [1, 0])
    LV: gl.constexpr = gl.SliceLayout(1, LP)
    WL: gl.constexpr = gl.BlockedLayout([1, W], [32, 1], [W, 1], [1, 0])
    c2 = gl.convert_layout(gl.reshape(c, [ROWS, V]), LP, assert_trivial=True)
    col = gl.arange(0, V, layout=gl.SliceLayout(0, LP))[None, :]
    # the lane's running sum, a scan over the warp's lanes, then the warps' totals through LDS
    run = gl.zeros_like(c2)
    for i in gl.static_range(V - 1):
        run += gl.where(col > i, gl.sum(gl.where(col == i, c2, 0), axis=1)[:, None], 0)
    lex, wtot = _wscan_ex(gl.sum(c2, axis=1))
    wid = gl.arange(0, ROWS, layout=LV) // 32
    scr.scatter(wtot, wid, 0)
    gl.barrier()
    wcol = (
        gl.zeros([ROWS, W], gl.int32, WL)
        + gl.arange(0, W, layout=gl.SliceLayout(0, WL))[None, :]
    )
    cw = gl.reshape(scr.gather(gl.reshape(wcol, [ROWS * W]), 0), [ROWS, W])
    myw = gl.convert_layout(wid, gl.SliceLayout(1, WL))
    pre = gl.convert_layout(gl.sum(gl.where(wcol < myw[:, None], cw, 0), axis=1), LV)
    ex2 = (pre + lex)[:, None] + run
    return gl.convert_layout(gl.reshape(ex2, [N]), c.type.layout, assert_trivial=True)


@gluon.jit
def _emit(
    k,
    valid,
    T,
    neq,
    ent,
    ob,
    out_row,
    val_row,
    scr,
    K: gl.constexpr,
    HAS_VALS: gl.constexpr,
):
    """Store entries above T and the first neq equal to T in index order: packed-count scan, LDS, wide stores."""
    gt = (valid & (k > T)).to(gl.int32)
    eq = (valid & (k == T)).to(gl.int32)
    c = gt | (eq << 16)
    ex = _prefix_packed(c, scr)
    eqb = ex >> 16
    o = (ex & 0xFFFF) + gl.minimum(eqb, neq)
    sel = ((gt != 0) | ((eq != 0) & (eqb < neq))) & (o < K)
    ob.scatter(ent, gl.where(sel, o, K), 0)  # slot K takes the entries not kept
    LK: gl.constexpr = gl.BlockedLayout(
        [max(K // (32 * gl.num_warps()), 1)], [32], [gl.num_warps()], [0]
    )
    i = gl.arange(0, K, layout=LK)
    e = ob.slice(0, K).load(LK)
    gl.amd.gfx1250.buffer_store(((e >> 32) & 0xFFFFFF).to(gl.int32), out_row, i)
    if HAS_VALS:
        gl.amd.gfx1250.buffer_store(
            e.to(gl.uint32).to(gl.float32, bitcast=True), val_row, i
        )


@gluon.jit
def _sample_threshold(
    row, L, K: gl.constexpr, S: gl.constexpr, hist, sm, RUN: gl.constexpr = 1
):
    """The m-th largest of S keys spread over the row (m: K's expected sample rank plus a margin), to 22 bits.

    RUN > 1 samples runs of RUN neighbours (a RUN-th of the lines fetched); L >= RUN.
    """
    LS: gl.constexpr = gl.BlockedLayout(
        [S // (32 * gl.num_warps())], [32], [gl.num_warps()], [0]
    )
    si = gl.arange(0, S, layout=LS)
    lam = (K * S) / L.to(gl.float32)
    z = gl.where(lam < FEW_RANK, Z_SIGMA_FEW, Z_SIGMA)
    m = gl.minimum((lam + z * gl.sqrt(lam)).to(gl.int32) + 2, S)
    if RUN > 1 and S // RUN >= 32 * gl.num_warps():
        NG: gl.constexpr = S // RUN
        LR: gl.constexpr = gl.BlockedLayout(
            [NG // (32 * gl.num_warps()), RUN], [32, 1], [gl.num_warps(), 1], [1, 0]
        )
        gi = gl.arange(0, NG, layout=gl.SliceLayout(1, LR))
        # a run's start, clamped so the whole run is inside the row
        g0 = gl.maximum(
            gl.minimum(((gi.to(gl.int64) * L) // NG).to(gl.int32), L - RUN), 0
        )
        rp = g0[:, None] + gl.arange(0, RUN, layout=gl.SliceLayout(0, LR))[None, :]
        xs2 = gl.amd.gfx1250.buffer_load(row, rp, mask=rp < L, other=0.0)
        sk = _key(gl.convert_layout(gl.reshape(xs2, [S]), LS, assert_trivial=True))
    else:
        spos = ((si.to(gl.int64) * L) // S).to(gl.int32)
        sk = _key(gl.amd.gfx1250.buffer_load(row, spos))
    # bins over the whole key range: no max reduction
    T, _t = _select(
        sk, si < S, m, (L * 0).to(gl.uint32), ~(L * 0).to(gl.uint32), hist, sm, 2
    )
    return T


@gluon.jit
def _select_list(
    lst,
    n,
    T,
    hist,
    sm,
    out_row,
    val_row,
    K: gl.constexpr,
    N: gl.constexpr,
    HAS_VALS: gl.constexpr,
):
    """Exact top-K of the n (< N) index-ordered LDS entries lst[:n], all keys above T, stored in index order."""
    LN: gl.constexpr = gl.BlockedLayout(
        [N // (32 * gl.num_warps())], [32], [gl.num_warps()], [0]
    )
    cv = gl.arange(0, N, layout=LN) < n
    e = lst.slice(0, N).load(LN)
    kc = _key(e.to(gl.uint32).to(gl.float32, bitcast=True))
    TS, need = _kth(kc, cv, K + 0 * n, T + 1, hist, sm, 3)
    _emit(kc, cv, TS, need, e, lst, out_row, val_row, sm[1], K, HAS_VALS)


@gluon.jit
def _row_in_registers(
    row,
    L,
    out_row,
    val_row,
    K: gl.constexpr,
    N: gl.constexpr,
    VEC: gl.constexpr,
    HAS_VALS: gl.constexpr,
):
    """Exact top-K of a row of L <= N entries held in registers (N per block), stored in index order."""
    W: gl.constexpr = gl.num_warps()
    ROWS: gl.constexpr = 32 * W
    NB: gl.constexpr = 1 << LOG_NB
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    LX: gl.constexpr = gl.BlockedLayout([N // ROWS], [32], [W], [0])
    # NB bins, then a junk bin a lane
    hist = gl.allocate_shared_memory(gl.int32, [2 * NB], SL)
    hist.store(
        gl.zeros([2 * NB], gl.int32, gl.BlockedLayout([2 * NB // ROWS], [32], [W], [0]))
    )
    sm = (
        hist.reshape([2 * ROWS, NB // ROWS]).slice(0, ROWS),
        gl.allocate_shared_memory(gl.int32, [W], SL),
        gl.allocate_shared_memory(gl.int32, [4], SL),
    )
    offs = gl.arange(0, N, layout=LX)
    inb = offs < L
    # whole VEC-groups, masked by their first entry (wide loads); a VEC-aligned row width ends a group
    X2: gl.constexpr = gl.BlockedLayout(
        [N // ROWS // VEC, VEC], [32, 1], [W, 1], [1, 0]
    )
    g2 = gl.arange(0, N // VEC, layout=gl.SliceLayout(1, X2)) * VEC
    ov2 = g2[:, None] + gl.arange(0, VEC, layout=gl.SliceLayout(0, X2))[None, :]
    x2 = gl.amd.gfx1250.buffer_load(row, ov2, mask=(g2 < L)[:, None], other=0.0)
    x = gl.convert_layout(gl.reshape(x2, [N]), LX, assert_trivial=True)
    kx = _key(x)
    T, neq = _kth(kx, inb, K + 0 * L, (L * 0).to(gl.uint32), hist, sm, 3)
    ent = x.to(gl.uint32, bitcast=True).to(gl.int64) | (offs.to(gl.int64) << 32)
    ob = gl.allocate_shared_memory(gl.int64, [2 * K], SL)
    _emit(kx, inb, T, neq, ent, ob, out_row, val_row, sm[1], K, HAS_VALS)


@gluon.jit
def _tile(
    big,
    q,
    n,
    row,
    cand,
    tp,
    tb,
    seg,
    CAP: gl.constexpr,
    OVF: gl.constexpr,
    GMAX: gl.constexpr,
):
    """Entries q < n of a stream -> (values, indices, valid): the row, or (big) the row's candidates in index order."""
    valid = q < n
    if big:
        # candidate q: its block from the prefix table, then segment or overflow slot
        bc = gl.maximum(_count_below(tp, q, GMAX, False) - 1, 0)
        eo = q - tp.gather(bc, 0)
        ph = gl.where(eo < seg, bc * seg + eo, CAP + tb.gather(bc, 0) + eo - seg)
        ph = gl.where(valid, gl.minimum(gl.maximum(ph, 0), CAP + OVF - 1), 0)
        e = gl.atomic_load(cand + ph, mask=valid, sem="relaxed", scope="gpu")
        idx = gl.where(valid, gl.minimum(gl.maximum(e, 0), 0xFFFFFF), 0)
        x = gl.amd.gfx1250.buffer_load(row, idx, mask=valid, other=0.0)
    else:
        x = gl.amd.gfx1250.buffer_load(row, q, mask=valid, other=0.0)
        idx = q
    return x, idx, valid


@gluon.jit
def _select_cand(
    row,
    cand,
    n,
    T,
    tp,
    tb,
    seg,
    hist,
    sm,
    ob,
    out_row,
    val_row,
    K: gl.constexpr,
    N: gl.constexpr,
    CAP: gl.constexpr,
    OVF: gl.constexpr,
    GMAX: gl.constexpr,
    HAS_VALS: gl.constexpr,
):
    """Exact top-K of a row's n (< N) stored candidates (keys above T), loaded and stored in index order."""
    LN: gl.constexpr = gl.BlockedLayout(
        [N // (32 * gl.num_warps())], [32], [gl.num_warps()], [0]
    )
    q = gl.arange(0, N, layout=LN)
    x, idx, cv = _tile(True, q, n, row, cand, tp, tb, seg, CAP, OVF, GMAX)
    kc = _key(x)
    TS, need = _kth(kc, cv, K + 0 * n, T + 1, hist, sm, 3)
    ent = x.to(gl.uint32, bitcast=True).to(gl.int64) | (idx.to(gl.int64) << 32)
    _emit(kc, cv, TS, need, ent, ob, out_row, val_row, sm[1], K, HAS_VALS)


@gluon.jit
def _topk_decode_kernel(
    logits_ptr,
    seq_ptr,
    out_ptr,
    val_ptr,
    cand_ptr,
    cand32_ptr,
    tab_ptr,
    ctr_ptr,
    wslot_ptr,
    stride0,
    out_stride0,
    val_stride0,
    next_n,
    width,
    K: gl.constexpr,
    CH: gl.constexpr,
    CAP: gl.constexpr,
    S: gl.constexpr,
    SCUT: gl.constexpr,
    SRUN: gl.constexpr,
    GMAX: gl.constexpr,
    OVF: gl.constexpr,
    SEGS: gl.constexpr,
    VEC: gl.constexpr,
    HAS_VALS: gl.constexpr,
    SHORT: gl.constexpr,
    num_warps: gl.constexpr,
):
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    NB: gl.constexpr = 1 << LOG_NB
    LX: gl.constexpr = gl.BlockedLayout([CH // ROWS], [32], [W], [0])
    LC: gl.constexpr = gl.BlockedLayout([CAP // ROWS], [32], [W], [0])
    LK: gl.constexpr = gl.BlockedLayout([max(K // ROWS, 1)], [32], [W], [0])
    LG: gl.constexpr = gl.BlockedLayout([max(GMAX // ROWS, 1)], [32], [W], [0])
    L1: gl.constexpr = gl.BlockedLayout([1], [32], [W], [0])
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])

    j = gl.program_id(0)
    r = gl.program_id(1)
    G = gl.num_programs(0)
    L = gl.minimum(
        gl.maximum(gl.load(seq_ptr + r // next_n) - next_n + r % next_n + 1, 0), width
    )
    row = logits_ptr + r.to(gl.int64) * stride0
    out_row = out_ptr + r.to(gl.int64) * out_stride0
    val_row = val_ptr + r.to(gl.int64) * val_stride0
    # rows up to 4 CH: one block (no exchange); longer: up to G blocks of at least CH values
    GE = gl.where(L <= 4 * CH, 1, gl.minimum(G, gl.cdiv(L, CH)))

    if L <= K:
        # the whole row in index order, -1 / -inf padded
        if j == 0:
            i = gl.arange(0, K, layout=LK)
            gl.store(out_row + i, gl.where(i < L, i, -1))
            if HAS_VALS:
                gl.store(
                    val_row + i,
                    gl.amd.gfx1250.buffer_load(row, i, mask=i < L, other=float("-inf")),
                )
    elif not SHORT:  # rows of a launch no wider than K never get here
        if (L <= CH // 2) & (j == 0):
            # one block: exact select over the row in registers
            _row_in_registers(row, L, out_row, val_row, K, CH // 2, VEC, HAS_VALS)
        elif (L <= CH) & (j == 0):
            _row_in_registers(row, L, out_row, val_row, K, CH, VEC, HAS_VALS)
        elif (L > CH) & (j < GE):
            hist = gl.allocate_shared_memory(
                gl.int32, [2 * NB], SL
            )  # NB bins, then a junk bin a lane
            hist.store(
                gl.zeros(
                    [2 * NB],
                    gl.int32,
                    gl.BlockedLayout([2 * NB // ROWS], [32], [W], [0]),
                )
            )
            sm = (
                hist.reshape([2 * ROWS, NB // ROWS]).slice(0, ROWS),
                gl.allocate_shared_memory(gl.int32, [W], SL),
                gl.allocate_shared_memory(gl.int32, [4], SL),
            )
            span = gl.cdiv(gl.cdiv(L, GE), 4) * 4
            # a block's own candidate slots; more go to the row's overflow
            seg = SEGS // GE
            lst = gl.allocate_shared_memory(
                gl.int64, [CAP], SL
            )  # slot CAP - 1 also takes lanes without an entry
            cs = gl.multiple_of(j * span, 4)
            ce = gl.minimum(cs + span, L)
            X2: gl.constexpr = gl.BlockedLayout(
                [CH // ROWS // VEC, VEC], [32, 1], [W, 1], [1, 0]
            )
            gv = gl.arange(0, CH // VEC, layout=gl.SliceLayout(1, X2)) * VEC
            vo = gv[:, None] + gl.arange(0, VEC, layout=gl.SliceLayout(0, X2))[None, :]
            # whole VEC-groups, masked by their first entry (wide loads); a VEC-aligned row width ends a group
            x2 = gl.amd.gfx1250.buffer_load(
                row, cs + vo, mask=(cs + gv < ce)[:, None], other=0.0
            )

            # ---- 1. sample threshold T, the same in every block (fewer samples for short rows) ----
            if L <= SCUT[0]:
                T = _sample_threshold(row, L, K, S // 8, hist, sm, SRUN[0])
            elif L <= SCUT[1]:
                T = _sample_threshold(row, L, K, S // 4, hist, sm, SRUN[1])
            elif L <= SCUT[2]:
                T = _sample_threshold(row, L, K, S // 2, hist, sm, SRUN[2])
            else:
                T = _sample_threshold(row, L, K, S, hist, sm, SRUN[3])

            # ---- 2. filter: key > T into the block's LDS list in index order, CH values a pass (next pass loading) ----
            EW: gl.constexpr = CH // ROWS
            BE: gl.constexpr = gl.BlockedLayout([1, EW], [32, 1], [W, 1], [1, 0])
            LVE: gl.constexpr = gl.SliceLayout(1, BE)
            WL: gl.constexpr = gl.BlockedLayout([1, W], [32, 1], [W, 1], [1, 0])
            fwid = gl.arange(0, ROWS, layout=LVE) // 32
            fmyw = gl.convert_layout(fwid, gl.SliceLayout(1, WL))
            fwcol = (
                gl.zeros([ROWS, W], gl.int32, WL)
                + gl.arange(0, W, layout=gl.SliceLayout(0, WL))[None, :]
            )
            xs = gl.allocate_shared_memory(gl.int32, [2 * W], SL)
            xs.store(gl.zeros([2 * W], gl.int32, gl.BlockedLayout([2 * W], [32], [W], [0])))
            # (above T, equal to T) counts so far, a lane
            fcnt = gl.zeros([ROWS], gl.int64, LVE)
            for c0 in range(cs, ce, CH):
                xn = gl.amd.gfx1250.buffer_load(
                    row, c0 + CH + vo, mask=(c0 + CH + gv < ce)[:, None], other=0.0
                )
                x = gl.convert_layout(gl.reshape(x2, [CH]), LX, assert_trivial=True)
                offs = c0 + gl.arange(0, CH, layout=LX)
                inb = offs < ce
                kx = _key(x)
                fgt = gl.convert_layout(
                    gl.reshape((inb & (kx > T)).to(gl.int32), [ROWS, EW]),
                    BE,
                    assert_trivial=True,
                )
                feq = gl.convert_layout(
                    gl.reshape((inb & (kx == T)).to(gl.int32), [ROWS, EW]),
                    BE,
                    assert_trivial=True,
                )
                fent = gl.convert_layout(
                    gl.reshape(
                        x.to(gl.uint32, bitcast=True).to(gl.int64)
                        | (offs.to(gl.int64) << 32),
                        [ROWS, EW],
                    ),
                    BE,
                    assert_trivial=True,
                )
                # ranks in the warp (registers), then the warps' packed (above, equal) counts: one barrier a pass
                fslot, fwn = _chain(fgt, EW)
                fpar = ((c0 - cs) // CH) % 2 * W  # alternate slots: a pass reads while the next writes
                xs.scatter(fwn | (_wred(gl.sum(feq, axis=1), "add") << 16), fwid + fpar, 0)
                gl.barrier()
                fcw = gl.reshape(
                    xs.gather(gl.reshape(fwcol + fpar, [ROWS * W]), 0), [ROWS, W]
                )
                fpre = gl.convert_layout(
                    gl.sum(gl.where(fwcol < fmyw[:, None], fcw, 0), axis=1), LVE
                )
                ftot = gl.convert_layout(gl.sum(fcw, axis=1), LVE)
                fpos = (fcnt.to(gl.int32) + (fpre & 0xFFFF))[:, None] + fslot
                fdst = gl.where((fgt != 0) & (fpos < CAP - 1), fpos, CAP - 1)
                lst.scatter(gl.reshape(fent, [CH]), gl.reshape(fdst, [CH]), 0)
                fcnt += (ftot & 0xFFFF).to(gl.int64) | ((ftot >> 16).to(gl.int64) << 32)
                x2 = xn
            fcall = gl.max(fcnt, axis=0)  # the same in every lane
            ngt = fcall.to(gl.int32)
            neq = (fcall >> 32).to(gl.int32)
            if (GE == 1) & (ngt >= K) & (ngt < CAP // 4):
                # one block: the candidates are all in LDS already
                _select_list(
                    lst, ngt, T, hist, sm, out_row, val_row, K, CAP // 4, HAS_VALS
                )
            elif (GE == 1) & (ngt >= K) & (ngt < CAP // 2):
                _select_list(
                    lst, ngt, T, hist, sm, out_row, val_row, K, CAP // 2, HAS_VALS
                )
            else:
                # block j's first seg entries go to its own segment, the rest to the row's overflow (one atomic reserve)
                base = ngt * 0
                if ngt > seg:
                    base = gl.atomic_add(
                        ctr_ptr + 2 * r, ngt - seg, sem="relaxed", scope="gpu"
                    )
                cbase = r.to(gl.int64) * (CAP + OVF + ROWS)
                # a candidate slot: its int32 index (the value is read back from the row)
                c32 = cand32_ptr + 2 * cbase
                # device-scope atomics (no L2 writeback), ordered by the store count wait; spare lanes: junk slots
                tid = gl.arange(0, ROWS, layout=L1)
                for i0 in range(0, ngt, ROWS):
                    q = i0 + tid
                    dq = gl.where(q < seg, j * seg + q, CAP + base + q - seg)
                    dq = gl.where(
                        (q < ngt) & (base + q - seg < OVF), dq, CAP + OVF + tid
                    )
                    gl.atomic_xchg(
                        c32 + dq,
                        (lst.gather(gl.minimum(q, CAP - 1), 0) >> 32).to(gl.int32),
                        sem="relaxed",
                        scope="gpu",
                    )
                tab_row = tab_ptr + r.to(gl.int64) * (2 * GMAX)
                gl.atomic_xchg(
                    tab_row + j,
                    base.to(gl.int64) | (ngt.to(gl.int64) << 32),
                    sem="relaxed",
                    scope="gpu",
                )
                gl.atomic_xchg(
                    tab_row + GMAX + j, neq.to(gl.int64), sem="relaxed", scope="gpu"
                )
                wslot = wslot_ptr + (r.to(gl.int64) * GMAX + j) * W + tid // 32
                gl.atomic_xchg(
                    wslot, tid, mask=tid % 32 == 0, sem="release", scope="cta"
                )
                gl.barrier()
                old = gl.atomic_add(ctr_ptr + 2 * r + 1, 1, sem="relaxed", scope="gpu")
                if old == GE - 1:
                    # ---- 3. last block: the (base, count) table and the segments, then an exact select ----
                    LC2: gl.constexpr = gl.BlockedLayout(
                        [SEGS // ROWS], [32], [W], [0]
                    )
                    ps = gl.arange(0, SEGS, layout=LC2)
                    # every segment slot, two a load, in one round trip with the table
                    LP2: gl.constexpr = gl.BlockedLayout(
                        [SEGS // 2 // ROWS, 2], [32, 1], [W, 1], [1, 0]
                    )
                    pp = gl.arange(0, SEGS // 2, layout=gl.SliceLayout(1, LP2))
                    epair = gl.atomic_load(
                        cand_ptr + cbase + pp, sem="relaxed", scope="gpu"
                    )
                    half = gl.arange(0, 2, layout=gl.SliceLayout(0, LP2))[None, :]
                    iseg = gl.convert_layout(
                        gl.reshape(
                            gl.where(
                                half == 0,
                                epair.to(gl.int32)[:, None],
                                (epair >> 32).to(gl.int32)[:, None],
                            ),
                            [SEGS],
                        ),
                        LC2,
                        assert_trivial=True,
                    )
                    jj = gl.arange(0, GMAX, layout=LG)
                    jm = jj < GE
                    te = gl.atomic_load(
                        tab_row + gl.where(jm, jj, 0), sem="relaxed", scope="gpu"
                    )
                    te = gl.where(jm, te, 0)
                    ceq = gl.atomic_load(
                        tab_row + GMAX + gl.where(jm, jj, 0), sem="relaxed", scope="gpu"
                    )
                    ceq = gl.where(jm, ceq, 0).to(gl.int32)
                    cgt = (te >> 32).to(gl.int32)
                    cb = te.to(gl.int32)
                    c3 = gl.sum(
                        cgt.to(gl.int64) | (ceq.to(gl.int64) << 32), axis=0
                    )  # both totals, one reduction
                    GT = c3.to(gl.int32)
                    EQ = (c3 >> 32).to(gl.int32)
                    pgt = gl.associative_scan(cgt, 0, _sum_combine) - cgt
                    tp = gl.allocate_shared_memory(gl.int32, [GMAX], SL)
                    tb = gl.allocate_shared_memory(gl.int32, [GMAX], SL)
                    tp.store(gl.where(jm, pgt, _INT_MAX))
                    tb.store(cb)
                    tc = gl.allocate_shared_memory(gl.int32, [GMAX], SL)
                    tc.store(gl.where(jm, cgt, 0))
                    if (GT >= K) & (gl.max(cgt, axis=0) <= seg):
                        # no overflow: the segments in slot order are the candidates in index order
                        cv = (ps % seg) < tc.gather(gl.minimum(ps // seg, GMAX - 1), 0)
                        ic = gl.where(cv, gl.minimum(gl.maximum(iseg, 0), L - 1), 0)
                        xc = gl.amd.gfx1250.buffer_load(row, ic, mask=cv, other=0.0)
                        kc = _key(xc)
                        TS, need = _kth(kc, cv, K + 0 * L, T + 1, hist, sm, 3)
                        eseg = xc.to(gl.uint32, bitcast=True).to(gl.int64) | (
                            ic.to(gl.int64) << 32
                        )
                        _emit(
                            kc, cv, TS, need, eseg, lst, out_row, val_row, sm[1], K, HAS_VALS,
                        )
                    elif (GT >= K) & (GT < CAP // 4):
                        # overflow: the candidates gathered in index order from segments and overflow
                        _select_cand(
                            row, c32, GT, T, tp, tb, seg, hist, sm, lst,
                            out_row, val_row, K, CAP // 4, CAP, OVF, GMAX, HAS_VALS,
                        )
                    elif (GT >= K) & (GT < CAP // 2):
                        _select_cand(
                            row, c32, GT, T, tp, tb, seg, hist, sm, lst,
                            out_row, val_row, K, CAP // 2, CAP, OVF, GMAX, HAS_VALS,
                        )
                    elif (GT >= K) & (GT < CAP):
                        _select_cand(
                            row, c32, GT, T, tp, tb, seg, hist, sm, lst,
                            out_row, val_row, K, CAP, CAP, OVF, GMAX, HAS_VALS,
                        )
                    elif (GT < K) & (GT + EQ >= K):
                        # T is the K-th key: every candidate, and the first K - GT entries equal to T in index order
                        need = K - GT
                        peq = gl.associative_scan(ceq, 0, _sum_combine) - ceq
                        # index arrays in the (here unused) LDS list; tidx slot K takes the lanes not kept
                        l32 = lst.reinterpret(gl.int32, [2 * CAP], SL)
                        aidx = l32.slice(0, K)
                        tidx = l32.slice(2 * K, 2 * K)
                        tidx.slice(0, K).store(gl.full([K], _INT_MAX, gl.int32, LK))
                        pk = gl.arange(0, K, layout=LK)
                        cv = pk < GT
                        blk = _count_below(tp, pk, GMAX, False) - 1
                        bc = gl.maximum(blk, 0)
                        eo = pk - tp.gather(bc, 0)
                        ph = gl.where(
                            eo < seg, bc * seg + eo, CAP + tb.gather(bc, 0) + eo - seg
                        )
                        ph = gl.where(
                            cv, gl.minimum(gl.maximum(ph, 0), CAP + OVF - 1), 0
                        )
                        e = gl.atomic_load(c32 + ph, mask=cv, sem="relaxed", scope="gpu")
                        ixc = gl.where(cv, gl.minimum(gl.maximum(e, 0), L - 1), 0)
                        v = gl.amd.gfx1250.buffer_load(row, ixc, mask=cv, other=0.0)
                        ix = gl.where(cv, ixc, _INT_MAX)
                        aidx.store(ix)
                        ti = gl.arange(0, CAP, layout=LC)
                        for b in range(GE):
                            e0 = gl.sum(gl.where(jj == b, peq, 0), axis=0)
                            eb = gl.sum(gl.where(jj == b, ceq, 0), axis=0)
                            if (eb > 0) & (e0 < need):
                                t0 = b * span
                                t1 = gl.minimum(t0 + span, L)
                                while (t0 < t1) & (e0 < need):
                                    o2 = t0 + ti
                                    xt = gl.amd.gfx1250.buffer_load(
                                        row, o2, mask=o2 < t1, other=0.0
                                    )
                                    et = ((o2 < t1) & (_key(xt) == T)).to(gl.int32)
                                    rk = (
                                        e0
                                        + gl.associative_scan(et, 0, _sum_combine)
                                        - et
                                    )
                                    st = (et != 0) & (rk < need)
                                    tidx.scatter(o2, gl.where(st, rk, K), 0)
                                    ot = rk + _count_below(aidx, o2, K, True)
                                    gl.amd.gfx1250.buffer_store(
                                        o2, out_row, ot, mask=st & (ot < K)
                                    )
                                    if HAS_VALS:
                                        gl.amd.gfx1250.buffer_store(
                                            xt, val_row, ot, mask=st & (ot < K)
                                        )
                                    e0 = e0 + gl.sum(et, axis=0)
                                    t0 = t0 + CAP
                        oa = pk + _count_below(tidx, ix, K, True)
                        gl.amd.gfx1250.buffer_store(ix, out_row, oa, mask=cv & (oa < K))
                        if HAS_VALS:
                            gl.amd.gfx1250.buffer_store(
                                v, val_row, oa, mask=cv & (oa < K)
                            )
                    else:
                        # sample missed: levels streamed over the stored candidates (or, if dropped, the row)
                        ti = gl.arange(0, CAP, layout=LC)
                        big = (
                            (GT >= K)
                            & (gl.max(cgt, axis=0) < CAP)
                            & (gl.sum(gl.maximum(cgt - seg, 0), axis=0) <= OVF)
                        )
                        n_src = gl.where(big, GT, L)
                        # too few candidates: one row pass keeps the keys above a sample threshold for 4 K
                        # (a second, full select only if that misses too)
                        T2 = T * 0
                        if (GT + EQ < K) & (GT < K):
                            T2 = _sample_threshold(row, L, 4 * K, S, hist, sm)
                        retry = L * 0 + 1
                        nl = L * 0
                        lo = T * 0
                        for attempt in gl.static_range(2):
                            if retry != 0:
                                lo = gl.where(big, T + 1, T * 0)
                                hi = ~(lo * 0)
                                need = K + 0 * L
                                done = need * 0
                                if (attempt == 0) & (GT + EQ < K) & (GT < K):
                                    lo = T2
                                    done = need * 0 + 1
                                for lvl in gl.static_range((32 + LOG_NB - 1) // LOG_NB):
                                    if done == 0:
                                        e = (
                                            ((hi - lo) >> 1)
                                            .to(gl.int32)
                                            .to(gl.float32)
                                            .to(gl.int32, bitcast=True)
                                            >> 23
                                        ) - 125
                                        s = gl.maximum(e - LOG_NB, 0)
                                        xt, it, vt = _tile(
                                            big,
                                            ti,
                                            n_src,
                                            row,
                                            c32,
                                            tp,
                                            tb,
                                            seg,
                                            CAP,
                                            OVF,
                                            GMAX,
                                        )
                                        for t0 in range(0, n_src, CAP):
                                            xn, itn, vn = _tile(
                                                big,
                                                t0 + CAP + ti,
                                                n_src,
                                                row,
                                                c32,
                                                tp,
                                                tb,
                                                seg,
                                                CAP,
                                                OVF,
                                                GMAX,
                                            )
                                            kt = _key(xt)
                                            mt = vt & (kt >= lo) & (kt <= hi)
                                            d = ((kt - lo) >> s).to(gl.int32)
                                            BC: gl.constexpr = gl.BlockedLayout(
                                                [1, CAP // ROWS],
                                                [32, 1],
                                                [W, 1],
                                                [1, 0],
                                            )
                                            d2 = gl.convert_layout(
                                                gl.reshape(d, [ROWS, CAP // ROWS]),
                                                BC,
                                                assert_trivial=True,
                                            )
                                            m2 = gl.convert_layout(
                                                gl.reshape(mt, [ROWS, CAP // ROWS]),
                                                BC,
                                                assert_trivial=True,
                                            )
                                            c2 = gl.arange(
                                                0,
                                                CAP // ROWS,
                                                layout=gl.SliceLayout(0, BC),
                                            )[None, :]
                                            _hist_add(
                                                hist, d2, m2, (c2 == 0) & (d2 >= -1)
                                            )
                                            xt, it, vt = xn, itn, vn
                                        b, above, cnt = _pick(
                                            sm[0], need, sm[1], sm[2], W
                                        )
                                        need = need - above
                                        lo = lo + (b.to(gl.uint32) << s)
                                        top = lo + ((1 << s) - 1).to(gl.uint32)
                                        hi = gl.minimum(
                                            hi, gl.where(top < lo, ~(lo * 0), top)
                                        )
                                        if K - need + cnt < CAP - 1:
                                            done = need * 0 + 1

                                # entries >= lo (or above lo, and lo's first need) to LDS in index order, then select
                                neq = gl.where(done == 0, need, _INT_MAX)
                                nl = L * 0
                                eqc = L * 0
                                xt, it, vt = _tile(
                                    big,
                                    ti,
                                    n_src,
                                    row,
                                    c32,
                                    tp,
                                    tb,
                                    seg,
                                    CAP,
                                    OVF,
                                    GMAX,
                                )
                                for t0 in range(0, n_src, CAP):
                                    xn, itn, vn = _tile(
                                        big,
                                        t0 + CAP + ti,
                                        n_src,
                                        row,
                                        c32,
                                        tp,
                                        tb,
                                        seg,
                                        CAP,
                                        OVF,
                                        GMAX,
                                    )
                                    kt = _key(xt)
                                    gt2 = (vt & (kt > lo)).to(gl.int32)
                                    eq2 = (vt & (kt == lo)).to(gl.int32)
                                    c2 = gt2 | (eq2 << 16)
                                    ex = gl.associative_scan(c2, 0, _sum_combine) - c2
                                    eqb = eqc + (ex >> 16)
                                    ct = ((gt2 != 0) | ((eq2 != 0) & (eqb < neq))).to(
                                        gl.int32
                                    )
                                    pt = (
                                        nl
                                        + gl.associative_scan(ct, 0, _sum_combine)
                                        - ct
                                    )
                                    ent = xt.to(gl.uint32, bitcast=True).to(
                                        gl.int64
                                    ) | (it.to(gl.int64) << 32)
                                    lst.scatter(
                                        ent,
                                        gl.where(
                                            (ct != 0) & (pt < CAP - 1), pt, CAP - 1
                                        ),
                                        0,
                                    )
                                    nl += gl.sum(ct, axis=0)
                                    eqc += gl.sum(eq2, axis=0)
                                    xt, it, vt = xn, itn, vn

                                retry = ((nl < K) | (nl >= CAP - 1)).to(gl.int32)
                        _select_list(
                            lst,
                            gl.minimum(nl, CAP - 1),
                            lo - 1,
                            hist,
                            sm,
                            out_row,
                            val_row,
                            K,
                            CAP,
                            HAS_VALS,
                        )
                    gl.store(ctr_ptr + 2 * r, 0)
                    gl.store(ctr_ptr + 2 * r + 1, 0)
