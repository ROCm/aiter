# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250 DSA decode top-k: launch 1 splits long rows over blocks (sample threshold, filter); launch 2 selects a row a block."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.standard import _sum_combine

from .topk_prefill import _hist_add, _pick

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
def _emit(
    k, valid, T, neq, ent, ob, out_row, val_row, K: gl.constexpr, HAS_VALS: gl.constexpr
):
    """Store entries above T and the first neq equal to T in index order: packed-count scan, LDS, wide stores."""
    gt = (valid & (k > T)).to(gl.int32)
    eq = (valid & (k == T)).to(gl.int32)
    c = gt | (eq << 16)
    ex = gl.associative_scan(c, 0, _sum_combine) - c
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
    _emit(kx, inb, T, neq, ent, ob, out_row, val_row, K, HAS_VALS)


@gluon.jit
def _lds_hist(W: gl.constexpr):
    """Zeroed LDS histogram (NB bins, then a junk bin a lane) and the _pick scratch."""
    ROWS: gl.constexpr = 32 * W
    NB: gl.constexpr = 1 << LOG_NB
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    hist = gl.allocate_shared_memory(gl.int32, [2 * NB], SL)
    hist.store(
        gl.zeros([2 * NB], gl.int32, gl.BlockedLayout([2 * NB // ROWS], [32], [W], [0]))
    )
    sm = (
        hist.reshape([2 * ROWS, NB // ROWS]).slice(0, ROWS),
        gl.allocate_shared_memory(gl.int32, [W], SL),
        gl.allocate_shared_memory(gl.int32, [4], SL),
    )
    return hist, sm


@gluon.jit
def _unkey(k):
    """Float of a key below the NaN key (inverse of _key)."""
    return gl.where(k >= 0x80000000, k ^ 0x80000000, ~k).to(gl.float32, bitcast=True)


@gluon.jit
def _max_combine(a, b):
    return gl.maximum(a, b)


@gluon.jit
def _minmax_combine(a0, a1, b0, b1):
    return gl.minimum(a0, b0), gl.maximum(a1, b1)


@gluon.jit
def _vbin(k, valid, need, hist, sm):
    """Linear value bins over the valid keys' range, one level: (ok, bin, #above, #in it, bins, low value, bins per unit).

    ok = 0 (nothing added) unless every valid key is finite and the range is not empty.
    """
    W: gl.constexpr = gl.num_warps()
    NB: gl.constexpr = 1 << LOG_NB
    kmin, kmax = gl.reduce(
        (gl.where(valid, k, 0xFFFFFFFF), gl.where(valid, k, 0)), 0, _minmax_combine
    )
    vlo = _unkey(kmin)
    span = _unkey(kmax) - vlo
    ok = (kmax < 0xFF800000) & (kmin > 0x007FFFFF) & (span > 1e-30)
    sc = gl.where(ok, NB / gl.where(ok, span, 1.0), 0.0)
    d = gl.minimum(gl.maximum(((_unkey(k) - vlo) * sc).to(gl.int32), 0), NB - 1)
    E: gl.constexpr = d.shape[0] // (32 * W)
    B2: gl.constexpr = gl.BlockedLayout([1, E], [32, 1], [W, 1], [1, 0])
    d2 = gl.convert_layout(gl.reshape(d, [32 * W, E]), B2, assert_trivial=True)
    m2 = gl.convert_layout(gl.reshape(valid & ok, [32 * W, E]), B2, assert_trivial=True)
    c2 = gl.arange(0, E, layout=gl.SliceLayout(0, B2))[None, :]
    b = need * 0
    above = need * 0
    cnt = need * 0
    if ok:
        _hist_add(hist, d2, m2, (c2 == 0) & (d2 >= -1))
        b, above, cnt = _pick(sm[0], need, sm[1], sm[2], W)
    return ok, b, above, cnt, d, vlo, sc, kmin, kmax


@gluon.jit
def _kth_fast(k, valid, need, hist, sm):
    """need-th largest of k[valid] -> (key T, entries equal to T to take): one value-bin level, then the bin's few keys ranked directly."""
    W: gl.constexpr = gl.num_warps()
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    FEW: gl.constexpr = 64
    ok, b, above, cnt, d, _vlo, _sc, kmin, kmax = _vbin(k, valid, need, hist, sm)
    T = kmin
    neq = need * 0
    if ok & (cnt <= FEW):
        nb = need - above
        f = (valid & (d == b)).to(gl.int32)
        pos = gl.associative_scan(f, 0, _sum_combine) - f
        lst = gl.allocate_shared_memory(gl.int32, [2 * FEW], SL)
        lst.scatter(
            k.to(gl.int32, bitcast=True), gl.where(f != 0, pos, FEW + pos % FEW), 0
        )
        # key i ranked against all of them: a FEW x FEW tile, 8 columns a lane
        SPT: gl.constexpr = FEW * FEW // (32 * W)
        LR: gl.constexpr = gl.BlockedLayout(
            [1, SPT], [32 // (FEW // SPT), FEW // SPT], [W, 1], [1, 0]
        )
        i = gl.arange(0, FEW, layout=gl.SliceLayout(1, LR))
        jx = gl.arange(0, FEW, layout=gl.SliceLayout(0, LR))
        ki = lst.slice(0, FEW).load(gl.SliceLayout(1, LR)).to(gl.uint32, bitcast=True)
        kj = lst.slice(0, FEW).load(gl.SliceLayout(0, LR)).to(gl.uint32, bitcast=True)
        live = (jx < cnt)[None, :]
        c2 = (live & (kj[None, :] > ki[:, None])).to(gl.int32) | (
            (live & (kj[None, :] == ki[:, None])).to(gl.int32) << 16
        )
        cs = gl.sum(c2, axis=1)
        ngt = cs & 0xFFFF
        nqe = cs >> 16
        hit = (i < cnt) & (ngt < nb) & (ngt + nqe >= nb)
        T = gl.max(gl.where(hit, ki, 0), axis=0)
        neq = gl.max(gl.where(hit, nb - ngt, 0), axis=0)
    else:
        T, neq = _select(k, valid, need, kmin, kmax, hist, sm, 3)
    return T, neq


@gluon.jit
def _sample_threshold(row, L, K: gl.constexpr, S: gl.constexpr, hist, sm):
    """Key at sample rank m (K's expected sample rank plus a margin) of S keys in runs of 4 spread over the row."""
    W: gl.constexpr = gl.num_warps()
    NG: gl.constexpr = S // 4
    X2: gl.constexpr = gl.BlockedLayout([NG // (32 * W), 4], [32, 1], [W, 1], [1, 0])
    LS: gl.constexpr = gl.BlockedLayout([S // (32 * W)], [32], [W], [0])
    g = gl.arange(0, NG, layout=gl.SliceLayout(1, X2))
    p = (((g.to(gl.int64) * L) // NG).to(gl.int32) >> 2) << 2
    o = p[:, None] + gl.arange(0, 4, layout=gl.SliceLayout(0, X2))[None, :]
    # a run of 4 is one wide load; a VEC-aligned row width ends a run
    v = gl.amd.gfx1250.buffer_load(row, o, mask=(p < L)[:, None], other=0.0)
    sk = _key(gl.convert_layout(gl.reshape(v, [S]), LS, assert_trivial=True))
    valid = gl.convert_layout(gl.reshape(o < L, [S]), LS, assert_trivial=True)
    lam = (K * S) / L.to(gl.float32)
    z = gl.where(lam < FEW_RANK, Z_SIGMA_FEW, Z_SIGMA)
    m = gl.minimum((lam + z * gl.sqrt(lam)).to(gl.int32) + 2, S)
    # one value-bin level: T below the bin holding the m-th sample; a crowded bin (ties, clusters) is resolved on keys
    ok, b, _above, cnt, _d, vlo, sc, lo, hi = _vbin(sk, valid, m, hist, sm)
    T = lo
    if ok & (cnt <= gl.maximum(m // 8, 16)):
        T = _key(vlo + b.to(gl.float32) / sc) - 1
    else:
        # three levels resolve the exact key: a tie group at T goes to the tie lists, not the candidates
        T, _t = _select(sk, valid, m, lo, hi, hist, sm, 3)
    return T


@gluon.jit
def _topk_decode_filter(
    logits_ptr,
    seq_ptr,
    slot_ptr,
    cand_ptr,
    tie_ptr,
    tab_ptr,
    stride0,
    next_n,
    width,
    K: gl.constexpr,
    CH: gl.constexpr,
    CAP: gl.constexpr,
    CHMIN: gl.constexpr,
    GMAX: gl.constexpr,
    NSL: gl.constexpr,
    VEC: gl.constexpr,
    num_warps: gl.constexpr,
):
    """Launch 1 of rows longer than CAP // 2: block j of row r keeps its span's keys above the row's sample threshold T."""
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    LX: gl.constexpr = gl.BlockedLayout([CH // ROWS], [32], [W], [0])
    j = gl.program_id(0)
    r = gl.program_id(1)
    G = gl.num_programs(0)
    L = gl.minimum(
        gl.maximum(gl.load(seq_ptr + r // next_n) - next_n + r % next_n + 1, 0), width
    )
    GE = gl.minimum(G, gl.cdiv(L, CHMIN))
    if (L > CAP // 2) & (j < GE):
        row = logits_ptr + r.to(gl.int64) * stride0
        span = gl.cdiv(gl.cdiv(L, GE), 4) * 4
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
        hist, sm = _lds_hist(W)
        if L <= 65536:
            T = _sample_threshold(row, L, K, 2048, hist, sm)
        elif L <= 524288:
            T = _sample_threshold(row, L, K, 4096, hist, sm)
        else:
            T = _sample_threshold(row, L, K, 8192, hist, sm)
        # a block's first SEGS candidates go to the row's slots (a power-of-two share of NSL), the rest to its segment
        ls = (
            NSL.bit_length()
            - 1
            - gl.maximum(
                ((GE - 1).to(gl.float32).to(gl.int32, bitcast=True) >> 23) - 126, 0
            )
        )
        sb = slot_ptr + r.to(gl.int64) * NSL + (j << ls)
        blk = (r * G + j).to(gl.int64)
        cb = cand_ptr + blk * (CAP // 4)
        tb = tie_ptr + blk * K
        ngt = L * 0
        neq = L * 0
        for c0 in range(cs, ce, CH):
            xn = gl.amd.gfx1250.buffer_load(
                row, c0 + CH + vo, mask=(c0 + CH + gv < ce)[:, None], other=0.0
            )
            x = gl.convert_layout(gl.reshape(x2, [CH]), LX, assert_trivial=True)
            offs = c0 + gl.arange(0, CH, layout=LX)
            inb = offs < ce
            kx = _key(x)
            c = (inb & (kx > T)).to(gl.int32) | ((inb & (kx == T)).to(gl.int32) << 16)
            ex = gl.associative_scan(c, 0, _sum_combine) - c
            gp = ngt + (ex & 0xFFFF)
            ep = neq + (ex >> 16)
            # keys above T: (value bits, index) at their rank; keys equal to T: the first K indices
            ent = x.to(gl.uint32, bitcast=True).to(gl.int64) | (offs.to(gl.int64) << 32)
            gl.amd.gfx1250.buffer_store(
                ent, sb, gp, mask=((c & 0xFFFF) != 0) & (gp < (1 << ls))
            )
            gl.amd.gfx1250.buffer_store(
                ent,
                cb,
                gp - (1 << ls),
                mask=((c & 0xFFFF) != 0)
                & (gp >= (1 << ls))
                & (gp - (1 << ls) < CAP // 4),
            )
            gl.amd.gfx1250.buffer_store(offs, tb, ep, mask=(c > 0xFFFF) & (ep < K))
            tot = gl.sum(c, axis=0)
            ngt += tot & 0xFFFF
            neq += tot >> 16
            x2 = xn
        tab_row = tab_ptr + r.to(gl.int64) * (2 * GMAX + 1)
        gl.store(tab_row + j, ngt)
        gl.store(tab_row + GMAX + j, neq)
        if j == 0:
            gl.store(tab_row + 2 * GMAX, T.to(gl.int32, bitcast=True))


@gluon.jit
def _cand(q, valid, tp, cgt, pre, jj, srow, cbase, ls, CAP: gl.constexpr):
    """Stored candidates q (index order, contiguous a lane) of a split row: block starts marked in LDS, a max scan, then slot or overflow."""
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    N: gl.constexpr = q.shape[0]
    own = gl.allocate_shared_memory(gl.int32, [2 * N], SL)  # slot N takes the unmarked
    own.slice(0, N).store(q * 0)
    own.scatter(jj, gl.where((cgt > 0) & (pre < N), pre, N), 0)
    b = gl.associative_scan(own.slice(0, N).load(q.type.layout), 0, _max_combine)
    p = q - tp.gather(b, 0)
    vs = valid & (p < (1 << ls))
    vo = valid & (p >= (1 << ls))
    e = gl.amd.gfx1250.buffer_load(
        srow, gl.where(vs, (b << ls) + p, 0), mask=vs, other=0
    )
    eo = gl.amd.gfx1250.buffer_load(
        cbase, gl.where(vo, b * (CAP // 4) + p - (1 << ls), 0), mask=vo, other=0
    )
    return gl.where(vo, eo, e)


@gluon.jit
def _select_cands(
    e, valid, T, hist, sm, out_row, val_row, K: gl.constexpr, HAS_VALS: gl.constexpr
):
    """Exact top-K of the valid entries e (keys above T, in index order), stored in index order."""
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    kc = _key(e.to(gl.uint32).to(gl.float32, bitcast=True))
    TS, need = _kth_fast(kc, valid, K + 0 * T.to(gl.int32), hist, sm)
    ob = gl.allocate_shared_memory(gl.int64, [2 * K], SL)
    _emit(kc, valid, TS, need, e, ob, out_row, val_row, K, HAS_VALS)


@gluon.jit
def _stream_select(
    row,
    L,
    hist,
    sm,
    out_row,
    val_row,
    K: gl.constexpr,
    CHF: gl.constexpr,
    HAS_VALS: gl.constexpr,
):
    """Exact top-K of the row in passes of CHF (rare: the sample threshold missed), stored in index order."""
    W: gl.constexpr = gl.num_warps()
    ROWS: gl.constexpr = 32 * W
    LF: gl.constexpr = gl.BlockedLayout([CHF // ROWS], [32], [W], [0])
    BC: gl.constexpr = gl.BlockedLayout([1, CHF // ROWS], [32, 1], [W, 1], [1, 0])
    ti = gl.arange(0, CHF, layout=LF)
    c2 = gl.arange(0, CHF // ROWS, layout=gl.SliceLayout(0, BC))[None, :]
    lo = (L * 0).to(gl.uint32)
    hi = ~lo
    need = K + L * 0
    done = L * 0
    neq = L * 0 + _INT_MAX
    for lvl in gl.static_range((32 + LOG_NB - 1) // LOG_NB):
        if done == 0:
            e = (
                ((hi - lo) >> 1).to(gl.int32).to(gl.float32).to(gl.int32, bitcast=True)
                >> 23
            ) - 125
            s = gl.maximum(e - LOG_NB, 0)
            for t0 in range(0, L, CHF):
                o = t0 + ti
                kt = _key(gl.amd.gfx1250.buffer_load(row, o, mask=o < L, other=0.0))
                mt = (o < L) & (kt >= lo) & (kt <= hi)
                d2 = gl.convert_layout(
                    gl.reshape(((kt - lo) >> s).to(gl.int32), [ROWS, CHF // ROWS]),
                    BC,
                    assert_trivial=True,
                )
                m2 = gl.convert_layout(
                    gl.reshape(mt, [ROWS, CHF // ROWS]), BC, assert_trivial=True
                )
                _hist_add(hist, d2, m2, (c2 == 0) & (d2 >= -1))
            b, above, cnt = _pick(sm[0], need, sm[1], sm[2], W)
            need = need - above
            lo = lo + (b.to(gl.uint32) << s)
            top = lo + ((1 << s) - 1).to(gl.uint32)
            hi = gl.minimum(hi, gl.where(top < lo, ~(lo * 0), top))
            if cnt == need:
                done = need * 0 + 1
            elif s == 0:
                done = need * 0 + 1
                neq = need
    # keys above lo, then lo's first neq, in index order
    ng = L * 0
    ne = L * 0
    for t0 in range(0, L, CHF):
        o = t0 + ti
        xt = gl.amd.gfx1250.buffer_load(row, o, mask=o < L, other=0.0)
        kt = _key(xt)
        c = ((o < L) & (kt > lo)).to(gl.int32) | (
            ((o < L) & (kt == lo)).to(gl.int32) << 16
        )
        ex = gl.associative_scan(c, 0, _sum_combine) - c
        eb = ne + (ex >> 16)
        sel = ((c & 0xFFFF) != 0) | ((c > 0xFFFF) & (eb < neq))
        op = ng + (ex & 0xFFFF) + gl.minimum(eb, neq)
        gl.amd.gfx1250.buffer_store(o, out_row, op, mask=sel & (op < K))
        if HAS_VALS:
            gl.amd.gfx1250.buffer_store(xt, val_row, op, mask=sel & (op < K))
        tot = gl.sum(c, axis=0)
        ng += tot & 0xFFFF
        ne += tot >> 16


@gluon.jit
def _topk_decode_select(
    logits_ptr,
    seq_ptr,
    out_ptr,
    val_ptr,
    slot_ptr,
    cand_ptr,
    tie_ptr,
    tab_ptr,
    stride0,
    out_stride0,
    val_stride0,
    next_n,
    width,
    G,
    K: gl.constexpr,
    CAP: gl.constexpr,
    CHMIN: gl.constexpr,
    GMAX: gl.constexpr,
    NSL: gl.constexpr,
    VEC: gl.constexpr,
    HAS_VALS: gl.constexpr,
    num_warps: gl.constexpr,
):
    """Launch 2, a block a row: rows up to CAP // 2 in registers; longer rows from launch 1's candidates (or ties)."""
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    LK: gl.constexpr = gl.BlockedLayout([max(K // ROWS, 1)], [32], [W], [0])
    LG: gl.constexpr = gl.BlockedLayout(
        [GMAX // 32], [32], [W], [0]
    )  # every warp holds the whole table
    LN: gl.constexpr = gl.BlockedLayout([NSL // ROWS], [32], [W], [0])
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    r = gl.program_id(0)
    # launch 1's table with the row length: one round trip
    tab_row = tab_ptr + r.to(gl.int64) * (2 * GMAX + 1)
    jj = gl.arange(0, GMAX, layout=LG)
    cgt0 = gl.load(tab_row + jj)
    ceq0 = gl.load(tab_row + GMAX + jj)
    T = gl.load(tab_row + 2 * GMAX).to(gl.uint32, bitcast=True)
    L = gl.minimum(
        gl.maximum(gl.load(seq_ptr + r // next_n) - next_n + r % next_n + 1, 0), width
    )
    row = logits_ptr + r.to(gl.int64) * stride0
    out_row = out_ptr + r.to(gl.int64) * out_stride0
    val_row = val_ptr + r.to(gl.int64) * val_stride0
    if L <= K:
        # the whole row in index order, -1 / -inf padded
        i = gl.arange(0, K, layout=LK)
        gl.store(out_row + i, gl.where(i < L, i, -1))
        if HAS_VALS:
            gl.store(
                val_row + i,
                gl.amd.gfx1250.buffer_load(row, i, mask=i < L, other=float("-inf")),
            )
    elif L <= CAP // 4:
        _row_in_registers(row, L, out_row, val_row, K, CAP // 4, VEC, HAS_VALS)
    elif L <= CAP // 2:
        _row_in_registers(row, L, out_row, val_row, K, CAP // 2, VEC, HAS_VALS)
    else:
        GE = gl.minimum(G, gl.cdiv(L, CHMIN))
        ls = (
            NSL.bit_length()
            - 1
            - gl.maximum(
                ((GE - 1).to(gl.float32).to(gl.int32, bitcast=True) >> 23) - 126, 0
            )
        )
        srow = slot_ptr + r.to(gl.int64) * NSL
        # every slot and its block's count, with the table: one round trip
        E: gl.constexpr = NSL // ROWS
        LS2: gl.constexpr = gl.BlockedLayout([1, E], [32, 1], [W, 1], [1, 0])
        t = gl.arange(0, ROWS, layout=gl.SliceLayout(1, LS2)) * E
        qs2 = t[:, None] + gl.arange(0, E, layout=gl.SliceLayout(0, LS2))[None, :]
        es = gl.convert_layout(
            gl.reshape(gl.amd.gfx1250.buffer_load(srow, qs2), [NSL]),
            LN,
            assert_trivial=True,
        )
        jm = jj < GE
        cgt = gl.where(jm, cgt0, 0)
        ceq = gl.where(jm, ceq0, 0)
        tc = gl.allocate_shared_memory(gl.int32, [GMAX], SL)
        tc.store(cgt)
        # a lane's E slots are one block's (E <= a block's share): one count a lane
        ns = tc.gather(gl.minimum(t >> ls, GMAX - 1), 0)
        vs = gl.convert_layout(
            gl.reshape((qs2 & ((1 << ls) - 1)) < ns[:, None], [NSL]),
            LN,
            assert_trivial=True,
        )
        c3 = gl.sum(
            cgt.to(gl.int64)
            | ((cgt > (1 << ls)).to(gl.int64) << 40)
            | ((cgt > (1 << ls) + CAP // 4).to(gl.int64) << 48),
            axis=0,
        )
        GT = (c3 & 0xFFFFFFFFFF).to(gl.int32)
        EQ = gl.sum(ceq, axis=0)
        hist, sm = _lds_hist(W)
        cbase = cand_ptr + (r * G).to(gl.int64) * (CAP // 4)
        if (GT >= K) & ((c3 >> 40) == 0):
            _select_cands(es, vs, T, hist, sm, out_row, val_row, K, HAS_VALS)
        else:
            pre = gl.associative_scan(cgt, 0, _sum_combine) - cgt
            tp = gl.allocate_shared_memory(gl.int32, [GMAX], SL)
            tp.store(gl.where(jm, pre, _INT_MAX))
            kept = (c3 >> 48) == 0  # no block threw candidates away
            if kept & (GT >= K) & (GT < CAP // 4):
                q = gl.arange(
                    0,
                    CAP // 4,
                    layout=gl.BlockedLayout([CAP // 4 // ROWS], [32], [W], [0]),
                )
                e = _cand(q, q < GT, tp, cgt, pre, jj, srow, cbase, ls, CAP)
                _select_cands(e, q < GT, T, hist, sm, out_row, val_row, K, HAS_VALS)
            elif kept & (GT >= K) & (GT < CAP // 2):
                q = gl.arange(
                    0,
                    CAP // 2,
                    layout=gl.BlockedLayout([CAP // 2 // ROWS], [32], [W], [0]),
                )
                e = _cand(q, q < GT, tp, cgt, pre, jj, srow, cbase, ls, CAP)
                _select_cands(e, q < GT, T, hist, sm, out_row, val_row, K, HAS_VALS)
            elif kept & (GT < K) & (GT + EQ >= K):
                # T is the K-th key: every candidate, and the first K - GT indices equal to T
                need = K - GT
                te = gl.allocate_shared_memory(gl.int32, [GMAX], SL)
                ceqk = gl.minimum(ceq, K)
                te.store(
                    gl.where(
                        jm, gl.associative_scan(ceqk, 0, _sum_combine) - ceqk, _INT_MAX
                    )
                )
                q = gl.arange(0, K, layout=LK)
                va = q < GT
                ea = _cand(q, va, tp, cgt, pre, jj, srow, cbase, ls, CAP)
                ia = gl.where(va, ((ea >> 32) & 0xFFFFFF).to(gl.int32), _INT_MAX)
                vb = q < need
                bt = gl.maximum(_count_below(te, q, GMAX, False) - 1, 0)
                tbase = tie_ptr + (r * G).to(gl.int64) * K
                ib = gl.amd.gfx1250.buffer_load(
                    tbase,
                    gl.where(vb, bt * K + q - te.gather(bt, 0), 0),
                    mask=vb,
                    other=0,
                )
                ib = gl.where(vb, ib, _INT_MAX)
                sa = gl.allocate_shared_memory(gl.int32, [K], SL)
                sb = gl.allocate_shared_memory(gl.int32, [K], SL)
                sa.store(ia)
                sb.store(ib)
                oa = q + _count_below(sb, ia, K, True)
                ob = q + _count_below(sa, ib, K, True)
                gl.amd.gfx1250.buffer_store(ia, out_row, oa, mask=va)
                gl.amd.gfx1250.buffer_store(ib, out_row, ob, mask=vb)
                if HAS_VALS:
                    gl.amd.gfx1250.buffer_store(
                        ea.to(gl.uint32).to(gl.float32, bitcast=True),
                        val_row,
                        oa,
                        mask=va,
                    )
                    gl.amd.gfx1250.buffer_store(
                        gl.amd.gfx1250.buffer_load(row, ib, mask=vb, other=0.0),
                        val_row,
                        ob,
                        mask=vb,
                    )
            else:
                # the sample threshold missed (too few or too many keys above it, or some thrown away): exact passes over the row
                _stream_select(
                    row, L, hist, sm, out_row, val_row, K, CAP // 2, HAS_VALS
                )
