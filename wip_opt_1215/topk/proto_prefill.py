"""Prototype optimized Gluon prefill top-k kernels (in-register <=8K + barrier-free stream >8K)."""
import re
import time
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.standard import _sum_combine

HB = gl.constexpr(11)
NBIN = gl.constexpr(1 << 11)
NVB = gl.constexpr(6)
_INT_MAX = gl.constexpr(0x7FFFFFFF)


@gluon.jit
def _to_key(x):
    """Order-preserving uint32 key: -0 == +0, NaN -> 0 (strictly lowest)."""
    bits = x.to(gl.uint32, bitcast=True)
    key = bits ^ (
        (bits.to(gl.int32, bitcast=True) >> 31).to(gl.uint32, bitcast=True) | 0x80000000
    )
    key = gl.where(key == 0x7FFFFFFF, 0x80000000, key)
    key = gl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0, key)
    return key


@gluon.jit
def _unkey(k):
    return gl.where(k >= 0x80000000, k ^ 0x80000000, ~k).to(gl.float32, bitcast=True)


@gluon.jit
def _minmax_combine(a0, a1, b0, b1):
    return gl.minimum(a0, b0), gl.maximum(a1, b1)


@gluon.jit
def _wred(v, op: gl.constexpr):
    W: gl.constexpr = v.shape[0] // 32
    L2: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [W, 1], [1, 0])
    v2 = gl.convert_layout(gl.reshape(v, [W, 32]), L2, assert_trivial=True)
    if op == "max":
        r = gl.max(v2, axis=1)
    elif op == "min":
        r = gl.min(v2, axis=1)
    elif op == "add":
        r = gl.sum(v2, axis=1)
    else:
        r = gl.reduce_or(v2, axis=1)
    r2 = gl.reshape(gl.zeros_like(v2) + r[:, None], [32 * W])
    return gl.convert_layout(r2, v.type.layout, assert_trivial=True)


@gluon.jit
def _wlevel(s, ex, lane, B: gl.constexpr):
    W: gl.constexpr = s.shape[0] // 32
    L4: gl.constexpr = gl.BlockedLayout(
        [1, 1, 1, 1], [1, 32 // (2 * B), 2, B], [W, 1, 1, 1], [3, 2, 1, 0]
    )
    s4 = gl.convert_layout(
        gl.reshape(s, [W, 32 // (2 * B), 2, B]), L4, assert_trivial=True
    )
    t = gl.reshape(gl.zeros_like(s4) + gl.sum(s4, axis=2)[:, :, None, :], [32 * W])
    t = gl.convert_layout(t, s.type.layout, assert_trivial=True)
    return t, gl.where((lane & B) != 0, ex + t - s, ex)


@gluon.jit
def _wscan_ex(v):
    lane = gl.arange(0, v.shape[0], layout=v.type.layout) % 32
    s, ex = _wlevel(v, v * 0, lane, 1)
    s, ex = _wlevel(s, ex, lane, 2)
    s, ex = _wlevel(s, ex, lane, 4)
    s, ex = _wlevel(s, ex, lane, 8)
    s, ex = _wlevel(s, ex, lane, 16)
    return ex, s


@gluon.jit
def _chain(p, V: gl.constexpr, base=0):
    LP: gl.constexpr = p.type.layout
    col = gl.arange(0, V, layout=gl.SliceLayout(0, LP))[None, :]
    m = (p != 0).to(gl.int32)
    c = gl.zeros_like(m)
    for k in gl.static_range(V - 1):
        c += gl.where(col > k, gl.sum(gl.where(col == k, m, 0), axis=1)[:, None], 0)
    n = gl.sum(gl.where(col == V - 1, c + m, 0), axis=1)
    ex, tot = _wscan_ex(n)
    b = gl.zeros(p.shape, gl.int32, LP) + base
    slot = b + ex[:, None] + c
    return slot, gl.max(b, axis=1) + tot


@gluon.jit
def _warp_exchange(scr, val, wid, LV: gl.constexpr, W: gl.constexpr):
    scr.scatter(val, gl.convert_layout(wid, LV), 0)
    gl.barrier()
    WL: gl.constexpr = gl.BlockedLayout([1, W], [32, 1], [W, 1], [1, 0])
    cols = gl.arange(0, W, layout=gl.SliceLayout(0, WL))
    gi = gl.zeros([32 * W, W], gl.int32, WL) + cols[None, :]
    cw = gl.reshape(scr.gather(gl.reshape(gi, [32 * W * W]), 0), [32 * W, W])
    myw = gl.convert_layout(wid, gl.SliceLayout(1, WL))
    pre = gl.sum(gl.where(cols[None, :] < myw[:, None], cw, 0), axis=1)
    return gl.convert_layout(pre, LV), gl.sum(
        scr.load(gl.BlockedLayout([W], [32], [W], [0])), axis=0
    )


@gluon.jit
def _pick(hv, need, scr, scr2, W: gl.constexpr):
    ROWS: gl.constexpr = 32 * W
    BPT: gl.constexpr = hv.shape[1]
    HL: gl.constexpr = gl.BlockedLayout([1, BPT], [32, 1], [W, 1], [1, 0])
    LV: gl.constexpr = gl.SliceLayout(1, HL)
    h = hv.load(HL)
    t = gl.arange(0, ROWS, layout=LV)
    c = gl.arange(0, BPT, layout=gl.SliceLayout(0, HL))
    tot = gl.sum(h, axis=1)
    wtot = _wred(tot, "add")
    ex, _ = _wscan_ex(tot)
    sinc = wtot - ex  # inclusive warp suffix sum
    wpre, call = _warp_exchange(scr, wtot, t // 32, LV, W)
    hv.store(gl.zeros([ROWS, BPT], gl.int32, HL))
    after = call - wpre - wtot + sinc - tot
    incl = gl.zeros_like(h)
    run = after
    for kk in gl.static_range(BPT):
        run = run + gl.sum(gl.where(c[None, :] == BPT - 1 - kk, h, 0), axis=1)
        incl = gl.where(c[None, :] == BPT - 1 - kk, run[:, None], incl)
    hit = (incl - h < need) & (incl >= need)
    hb = gl.max(gl.where(hit, t[:, None] * BPT + c[None, :], -1), axis=1)
    scr2.scatter(
        hb | (gl.sum(gl.where(hit, incl - h, 0), axis=1) << 12),
        gl.where(hb >= 0, 0, 2),
        0,
    )
    scr2.scatter(gl.sum(gl.where(hit, h, 0), axis=1), gl.where(hb >= 0, 1, 3), 0)
    gl.barrier()
    LW1: gl.constexpr = gl.BlockedLayout([1], [32], [W], [0])
    v = gl.max(scr2.slice(0, 1).load(LW1), axis=0)
    return v & 4095, v >> 12, gl.max(scr2.slice(1, 1).load(LW1), axis=0)


@gluon.jit
def _hist_add_2d(hist, digit, cand):
    """Per-lane first-bin aggregated atomic histogram scatter on 2D [ROWS, E] tensors."""
    E: gl.constexpr = digit.shape[1]
    first = (gl.arange(0, E, layout=gl.SliceLayout(0, digit.type.layout)) == 0)[None, :]
    d0 = gl.max(gl.where(first, digit, -1), axis=1)[:, None]
    n0 = gl.sum(((digit == d0) & cand).to(gl.int32), axis=1)[:, None]
    N: gl.constexpr = digit.numel
    val = gl.reshape(gl.where(first, n0, 1), [N])
    off = gl.where(first, d0, digit)
    msk = gl.where(first, n0 > 0, cand & (digit != d0))
    hist.atomic_scatter_add(val, gl.reshape(off, [N]), 0, mask=gl.reshape(msk, [N]))


@gluon.jit
def _radix_select_2d(k, valid, need, lo, hi, hist, hist2d, scr, scr2, W: gl.constexpr, LEVELS: gl.constexpr = 3):
    """Exact need-th largest of k[valid] in [lo, hi] via radix histogram."""
    neq = need * 0 + _INT_MAX
    done = need * 0
    for lvl in gl.static_range(LEVELS):
        if done == 0:
            e = (
                ((hi - lo) >> 1).to(gl.int32).to(gl.float32).to(gl.int32, bitcast=True)
                >> 23
            ) - 125
            s = gl.maximum(e - HB, 0)
            m = valid & (k >= lo) & (k <= hi)
            d = ((k - lo) >> s).to(gl.int32)
            _hist_add_2d(hist, d, m)
            gl.barrier()
            b, above, cnt = _pick(hist2d, need, scr, scr2, W)
            need = need - above
            lo = lo + (b.to(gl.uint32) << s)
            top = lo + ((1 << s) - 1).to(gl.uint32)
            hi = gl.minimum(hi, gl.where(top < lo, ~(lo * 0), top))
            if cnt == need:
                done = need * 0 + 1
            elif (s == 0) | (lo == hi):
                done = need * 0 + 1
                neq = need
    return lo, neq


@gluon.jit
def _kth_fast_2d(k, valid, need, hist, hist2d, scr, scr2, lst_small, W: gl.constexpr):
    """Fast exact need-th largest of 2D [ROWS, E] keys k[valid] -> (T, neq)."""
    ROWS: gl.constexpr = 32 * W
    FEW: gl.constexpr = 64
    L1D: gl.constexpr = gl.BlockedLayout([k.numel // ROWS], [32], [W], [0])
    k1 = gl.convert_layout(gl.reshape(k, [k.numel]), L1D, assert_trivial=True)
    v1 = gl.convert_layout(gl.reshape(valid, [k.numel]), L1D, assert_trivial=True)
    kmin, kmax = gl.reduce(
        (gl.where(v1, k1, 0xFFFFFFFF), gl.where(v1, k1, 0)), 0, _minmax_combine
    )
    T = kmin
    neq = need * 0 + _INT_MAX
    if kmin == kmax:
        T = kmin
        neq = need
    else:
        vlo = _unkey(kmin)
        vhi = _unkey(kmax)
        span = vhi - vlo
        ok = (kmax < 0xFF800000) & (kmin >= 0x00800000) & (span > 1e-30) & (span < 1e30)
        if ok:
            sc = NBIN / gl.where(ok, span, 1.0)
            d = gl.minimum(gl.maximum(((_unkey(k) - vlo) * sc).to(gl.int32), 0), NBIN - 1)
            _hist_add_2d(hist, d, valid)
            gl.barrier()
            b, above, cnt = _pick(hist2d, need, scr, scr2, W)
            nb = need - above
            if cnt == nb:
                # whole bin b is needed: pick min key of bin b, take all
                inb1 = v1 & (gl.convert_layout(gl.reshape(d, [k.numel]), L1D, assert_trivial=True) == b)
                T = gl.min(gl.where(inb1, k1, 0xFFFFFFFF), axis=0)
                neq = nb * 0 + _INT_MAX
            elif cnt <= FEW:
                inb1 = v1 & (gl.convert_layout(gl.reshape(d, [k.numel]), L1D, assert_trivial=True) == b)
                f = inb1.to(gl.int32)
                pos = gl.associative_scan(f, 0, _sum_combine) - f
                lst_small.scatter(
                    k1.to(gl.int32, bitcast=True),
                    gl.where(f != 0, pos, FEW + (pos & (FEW - 1))),
                    0,
                )
                gl.barrier()
                SPT: gl.constexpr = FEW * FEW // ROWS
                LR: gl.constexpr = gl.BlockedLayout(
                    [1, SPT], [32 // (FEW // SPT), FEW // SPT], [W, 1], [1, 0]
                )
                i = gl.arange(0, FEW, layout=gl.SliceLayout(1, LR))
                jx = gl.arange(0, FEW, layout=gl.SliceLayout(0, LR))
                ki = lst_small.slice(0, FEW).load(gl.SliceLayout(1, LR)).to(gl.uint32, bitcast=True)
                kj = lst_small.slice(0, FEW).load(gl.SliceLayout(0, LR)).to(gl.uint32, bitcast=True)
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
                inb = valid & (d == b)
                inb1 = gl.convert_layout(gl.reshape(inb, [k.numel]), L1D, assert_trivial=True)
                blo, bhi = gl.reduce(
                    (gl.where(inb1, k1, 0xFFFFFFFF), gl.where(inb1, k1, 0)), 0, _minmax_combine
                )
                if blo == bhi:
                    T = blo
                    neq = nb
                else:
                    T, neq = _radix_select_2d(k, inb, nb, blo, bhi, hist, hist2d, scr, scr2, W, 3)
        else:
            T, neq = _radix_select_2d(k, valid, need, kmin, kmax, hist, hist2d, scr, scr2, W, 3)
    return T, neq


@gluon.jit
def _emit_2d(k, valid, idx, x_val, T, neq, out_row, val_row, scr, wid, K: gl.constexpr, W: gl.constexpr, HAS_VALS: gl.constexpr):
    """Emit all valid entries with k > T and first neq entries with k == T (unordered across warps)."""
    E: gl.constexpr = k.shape[1]
    LV: gl.constexpr = gl.SliceLayout(1, k.type.layout)
    gt = valid & (k > T)
    eq = valid & (k == T)
    sg, ng = _chain(gt.to(gl.int32), E)
    se, nq = _chain(eq.to(gl.int32), E)
    packed = ng | (nq << 13)
    gl.barrier()
    wp, tpk = _warp_exchange(scr, packed, wid, LV, W)
    above = tpk & 0x1FFF
    need_eq = gl.minimum(neq, gl.maximum(K - above, 0))
    gb = (wp & 0x1FFF)[:, None]
    eb = (wp >> 13)[:, None]
    gpos = gb + sg
    epos = eb + se
    keep = gt | (eq & (epos < need_eq))
    pos = gl.where(gt, gpos, above + epos)
    gl.amd.gfx1250.buffer_store(idx, out_row, pos, mask=keep & (pos < K))
    if HAS_VALS:
        gl.amd.gfx1250.buffer_store(x_val, val_row, pos, mask=keep & (pos < K))


@gluon.jit
def _topk_prefill_reg_kernel(
    logits_ptr,
    ks_ptr,
    ke_ptr,
    out_ptr,
    val_ptr,
    stride0,
    out_stride0,
    val_stride0,
    K: gl.constexpr,
    N: gl.constexpr,
    HAS_VALS: gl.constexpr,
    num_warps: gl.constexpr,
):
    """Single-pass in-register prefill top-k for rows with width <= N (4096 or 8192)."""
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    E: gl.constexpr = N // ROWS
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    OL: gl.constexpr = gl.BlockedLayout([max(K // ROWS, 1)], [32], [W], [0])
    row = gl.program_id(0)
    ks = gl.load(ks_ptr + row)
    L = gl.maximum(gl.load(ke_ptr + row), ks) - ks
    out_row = out_ptr + row.to(gl.int64) * out_stride0
    val_row = val_ptr + row.to(gl.int64) * val_stride0
    seg_ptr = logits_ptr + row.to(gl.int64) * stride0 + ks
    if L <= K:
        i = gl.arange(0, K, layout=OL)
        gl.amd.gfx1250.buffer_store(gl.where(i < L, i, -1), out_row, i)
        if HAS_VALS:
            v = gl.amd.gfx1250.buffer_load(seg_ptr, i, mask=i < L, other=float("-inf"))
            gl.amd.gfx1250.buffer_store(v, val_row, i)
    else:
        hist = gl.allocate_shared_memory(gl.int32, [NBIN], SL)
        hist.store(gl.zeros([NBIN], gl.int32, gl.BlockedLayout([NBIN // ROWS], [32], [W], [0])))
        hist2d = hist.reshape([ROWS, NBIN // ROWS])
        scr = gl.allocate_shared_memory(gl.int32, [W], SL)
        scr2 = gl.allocate_shared_memory(gl.int32, [4], SL)
        lst_small = gl.allocate_shared_memory(gl.int32, [128], SL)
        # Coalesced float4 loads: [ROWS, E] where lane l reads contiguous blocks of 4
        L2: gl.constexpr = gl.BlockedLayout([1, E], [32, 1], [W, 1], [1, 0])
        r = gl.arange(0, ROWS, layout=gl.SliceLayout(1, L2))
        c = gl.arange(0, E, layout=gl.SliceLayout(0, L2))
        # Interleave in groups of 4 so each 4-float load is 128B coalesced across 32 lanes
        idx = (c[None, :] // 4) * (ROWS * 4) + r[:, None] * 4 + (c[None, :] % 4)
        valid = idx < L
        x = gl.amd.gfx1250.buffer_load(seg_ptr, idx, mask=valid, other=float("-inf"))
        kx = _to_key(x)
        gl.barrier()
        T, neq = _kth_fast_2d(kx, valid, K + 0 * L, hist, hist2d, scr, scr2, lst_small, W)
        _emit_2d(kx, valid, idx, x, T, neq, out_row, val_row, scr, r // 32, K, W, HAS_VALS)


@gluon.jit
def _exact_stream_select(
    seg_ptr, L, hist, hist2d, scr, scr2, out_row, val_row,
    K: gl.constexpr, VPT: gl.constexpr, W: gl.constexpr, HAS_VALS: gl.constexpr,
):
    """Compact 3-pass exact streaming radix fallback (only on rare sample miss/overflow)."""
    ROWS: gl.constexpr = 32 * W
    CH: gl.constexpr = ROWS * VPT
    LX: gl.constexpr = gl.BlockedLayout([1, VPT], [32, 1], [W, 1], [1, 0])
    LV: gl.constexpr = gl.SliceLayout(1, LX)
    r = gl.arange(0, ROWS, layout=LV)
    c = gl.arange(0, VPT, layout=gl.SliceLayout(0, LX))
    pos = (c[None, :] // 4) * (ROWS * 4) + r[:, None] * 4 + (c[None, :] % 4)
    wid = r // 32
    lo = (0 * L).to(gl.uint32)
    hi = ~lo
    need = K + 0 * L
    done = 0 * L
    neq = 0 * L + _INT_MAX
    for lvl in gl.static_range(3):
        if done == 0:
            e = (((hi - lo) >> 1).to(gl.int32).to(gl.float32).to(gl.int32, bitcast=True) >> 23) - 125
            s = gl.maximum(e - HB, 0)
            for base in range(0, L, CH):
                idx = base + pos
                valid = idx < L
                x = gl.amd.gfx1250.buffer_load(seg_ptr, idx, mask=valid, other=float("nan"))
                kx = _to_key(x)
                m = valid & (kx >= lo) & (kx <= hi)
                _hist_add_2d(hist, ((kx - lo) >> s).to(gl.int32), m)
            gl.barrier()
            b, above, cnt = _pick(hist2d, need, scr, scr2, W)
            need = need - above
            lo = lo + (b.to(gl.uint32) << s)
            top = lo + ((1 << s) - 1).to(gl.uint32)
            hi = gl.minimum(hi, gl.where(top < lo, ~(lo * 0), top))
            if cnt == need:
                done = 0 * L + 1
            elif (s == 0) | (lo == hi):
                done = 0 * L + 1
                neq = need
    # Emit pass
    ng_tot = 0 * L
    ne_tot = 0 * L
    for base in range(0, L, CH):
        idx = base + pos
        valid = idx < L
        x = gl.amd.gfx1250.buffer_load(seg_ptr, idx, mask=valid, other=float("nan"))
        kx = _to_key(x)
        gt = valid & (kx > lo)
        eq = valid & (kx == lo)
        sg, ng = _chain(gt.to(gl.int32), VPT)
        se, nq = _chain(eq.to(gl.int32), VPT)
        gl.barrier()
        wp, tpk = _warp_exchange(scr, ng | (nq << 13), wid, LV, W)
        gp = ng_tot + (wp & 0x1FFF)[:, None] + sg
        ep = ne_tot + (wp >> 13)[:, None] + se
        keep_gt = gt & (gp < K)
        keep_eq = eq & (ep < neq) & (K - (neq - ep) < K)
        # Write gt from front, eq from back (prefill output is unordered!)
        # Wait: writing gt at gp and eq at (K - 1 - ep) is 100% collision-free because total_gt + neq == K!
        # Double check: when cnt == need (neq == _INT_MAX), total_gt + total_eq == K, and ep < total_eq <= K - total_gt!
        # So gp in [0, total_gt - 1] and K - 1 - ep in [total_gt, K - 1] NEVER COLLIDE!
        wpos = gl.where(gt, gp, K - 1 - ep)
        keep = (gt & (gp < K)) | (eq & (ep < neq) & (wpos >= 0))
        gl.amd.gfx1250.buffer_store(idx, out_row, wpos, mask=keep)
        if HAS_VALS:
            gl.amd.gfx1250.buffer_store(x, val_row, wpos, mask=keep)
        ng_tot += tpk & 0x1FFF
        ne_tot += tpk >> 13


@gluon.jit
def _compact_fast(x, thr, base, idx, lst64, wid, lane, CAPW: gl.constexpr, WARP_JUNK: gl.constexpr):
    """Append x > thr as (x, idx) to warp's LDS list; NO overflow flag atomic inside loop."""
    m = x > thr
    slot, nb = _chain(m.to(gl.int32), x.shape[1], base + wid * CAPW)
    nb = nb - gl.max(wid, axis=1) * CAPW
    ent = x.to(gl.uint32, bitcast=True).to(gl.int64) | (idx.to(gl.int64) << 32)
    if WARP_JUNK:
        junk = lst64.shape[0] - 64 + wid
    else:
        junk = lst64.shape[0] - 64 + lane[:, None]
    dst = gl.where(m, gl.minimum(slot, wid * CAPW + (CAPW - 1)), junk)
    lst64.scatter(gl.reshape(ent, [x.numel]), gl.reshape(dst, [x.numel]), 0)
    return nb


@gluon.jit
def _topk_prefill_stream_kernel(
    logits_ptr,
    ks_ptr,
    ke_ptr,
    out_ptr,
    val_ptr,
    stride0,
    out_stride0,
    val_stride0,
    K: gl.constexpr,
    VPT: gl.constexpr,
    CAPW: gl.constexpr,
    TGT_NUM: gl.constexpr,
    RMIN: gl.constexpr,
    RANK_SIGMAS: gl.constexpr,
    WARP_JUNK: gl.constexpr,
    HAS_VALS: gl.constexpr,
    num_warps: gl.constexpr,
):
    """Barrier-free direct buffer_load streaming prefill top-k + fast value-bin list select."""
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    CH: gl.constexpr = ROWS * VPT
    LX: gl.constexpr = gl.BlockedLayout([1, VPT], [32, 1], [W, 1], [1, 0])
    LV: gl.constexpr = gl.SliceLayout(1, LX)
    LS: gl.constexpr = gl.BlockedLayout([1, 8], [32, 1], [W, 1], [1, 0])
    OL: gl.constexpr = gl.BlockedLayout([max(K // ROWS, 1)], [32], [W], [0])
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])

    row = gl.program_id(0)
    ks = gl.load(ks_ptr + row)
    L = gl.maximum(gl.load(ke_ptr + row), ks) - ks
    out_row = out_ptr + row.to(gl.int64) * out_stride0
    val_row = val_ptr + row.to(gl.int64) * val_stride0
    seg_ptr = logits_ptr + row.to(gl.int64) * stride0 + ks

    if L <= K:
        i = gl.arange(0, K, layout=OL)
        gl.amd.gfx1250.buffer_store(gl.where(i < L, i, -1), out_row, i)
        if HAS_VALS:
            v = gl.amd.gfx1250.buffer_load(seg_ptr, i, mask=i < L, other=float("-inf"))
            gl.amd.gfx1250.buffer_store(v, val_row, i)
    else:
        # LDS: lst64 (4096 int64 = 32 KB; CAPW=504 -> 8*504=4032 + 64 junk slots!) + hist (8 KB) + tiny scratch
        LST64_N: gl.constexpr = 4096 if W * CAPW + 64 <= 4096 else 8192
        lst64 = gl.allocate_shared_memory(gl.int64, [LST64_N], SL)
        hist = gl.allocate_shared_memory(gl.int32, [NBIN], SL)
        hist2d = hist.reshape([ROWS, NBIN // ROWS])
        scr = gl.allocate_shared_memory(gl.int32, [W], SL)
        scr2 = gl.allocate_shared_memory(gl.int32, [4], SL)
        lst_small = gl.allocate_shared_memory(gl.int32, [128], SL)

        # ---- 1. Sample 256*8 = 2048 values with register bisection (ZERO LDS hist!) ----
        rs = gl.arange(0, ROWS, layout=gl.SliceLayout(1, LS))
        cs = gl.arange(0, 8, layout=gl.SliceLayout(0, LS))
        swid = rs // 32
        start = (((rs % 32) * W + swid) * ((L - 8) // (ROWS - 1))) & ~3
        sx = gl.amd.gfx1250.buffer_load(seg_ptr, start[:, None] + cs[None, :])

        # Zero hist while sx is in flight!
        hist.store(gl.zeros([NBIN], gl.int32, gl.BlockedLayout([NBIN // ROWS], [32], [W], [0])))

        NSW: gl.constexpr = 32 * 8
        pw = gl.fdiv((K * NSW) + 0.0 * L, L.to(gl.float32))
        vw = pw * (1.0 / W) - pw * gl.fdiv(K + 0.0 * L, L.to(gl.float32)) * (1.0 / W)
        sw = vw * gl.rsqrt(gl.maximum(vw, 1e-12))
        rankw = gl.minimum(
            (pw * (TGT_NUM / 16)).to(gl.int32),
            (pw + RANK_SIGMAS * sw).to(gl.int32) + 1,
        )
        allrow = rankw >= NSW
        rankw = gl.minimum(gl.maximum(rankw, max(RMIN // W, 1)), NSW)

        lo = gl.maximum(_wred(gl.min(sx, axis=1), "min"), -3.0e38)
        hi = gl.minimum(_wred(gl.max(sx, axis=1), "max"), 3.0e38)
        clo = (lo * 0.0).to(gl.int32) + NSW
        chi = clo * 0
        for _ in gl.static_range(NVB):
            mid = lo * 0.5 + hi * 0.5
            c = _wred(gl.sum((sx >= mid[:, None]).to(gl.int32), axis=1), "add")
            ok = c >= rankw
            lo = gl.where(ok, mid, lo)
            hi = gl.where(ok, hi, mid)
            clo = gl.where(ok, c, clo)
            chi = gl.where(ok, chi, c)
        lo = lo + (hi - lo) * gl.fdiv(
            (clo - rankw).to(gl.float32), gl.maximum(clo - chi, 1).to(gl.float32)
        )
        scr.scatter(lo.to(gl.int32, bitcast=True), swid, 0)
        gl.barrier()
        wt = scr.load(gl.BlockedLayout([W], [32], [W], [0])).to(gl.float32, bitcast=True)
        tmean = gl.sum(wt * (1.0 / W), axis=0)
        # Subtract 1 ULP in key space so boundary values pass > T
        tkey = gl.where(allrow, (0 * L).to(gl.uint32) + 0x007FFFFF, _to_key(tmean))
        tkey = gl.where(tkey > 0, tkey - 1, tkey)
        tt = _unkey(tkey)

        # ---- 2. Barrier-free double-buffered direct buffer_load streaming ----
        r = gl.arange(0, ROWS, layout=LV)
        col = gl.arange(0, VPT, layout=gl.SliceLayout(0, LX))
        wid = r // 32
        lane = r % 32
        # Coalesced float4 loads, warps interleaved every 128 floats (32 lanes * 4 floats)
        pos = (col[None, :] // 4) * (ROWS * 4) + r[:, None] * 4 + (col[None, :] % 4)
        cnt = gl.zeros([ROWS], gl.int32, LV)
        if tkey > 0:
            # Prefetch chunk 0
            idx0 = pos
            x_cur = gl.amd.gfx1250.buffer_load(seg_ptr, idx0, mask=idx0 < L, other=float("nan"))
            NCH = gl.cdiv(L, CH)
            for ch in range(NCH):
                nxt_idx = (ch + 1) * CH + pos
                x_nxt = gl.amd.gfx1250.buffer_load(
                    seg_ptr, nxt_idx, mask=(ch + 1 < NCH) & (nxt_idx < L), other=float("nan")
                )
                cnt = _compact_fast(
                    x_cur, tt, cnt[:, None], ch * CH + pos, lst64, wid[:, None], lane, CAPW, WARP_JUNK
                )
                x_cur = x_nxt

        gl.barrier()
        wpre, total = _warp_exchange(scr, cnt, wid, LV, W)
        max_cnt = gl.max(cnt, axis=0)
        gl.barrier()

        # ---- 3. Fast select from LDS list OR tie-fill OR exact fallback ----
        if (tkey > 0) & (max_cnt <= CAPW):
            E_LST: gl.constexpr = (CAPW + 31) // 32
            if total >= K:
                # All top-K are inside lst64! Load each warp's list in [ROWS, E_LST]
                LR: gl.constexpr = gl.BlockedLayout([1, E_LST], [32, 1], [W, 1], [1, 0])
                rr = gl.arange(0, ROWS, layout=gl.SliceLayout(1, LR))
                ec = gl.arange(0, E_LST, layout=gl.SliceLayout(0, LR))
                lc = gl.convert_layout(cnt, gl.SliceLayout(1, LR))
                lj = ec[None, :] * 32 + (rr % 32)[:, None]
                slot = (rr // 32)[:, None] * CAPW + gl.minimum(lj, CAPW - 1)
                sel = lj < lc[:, None]
                ent = gl.reshape(lst64.gather(gl.reshape(slot, [slot.numel]), 0), slot.shape)
                xv = ent.to(gl.uint32).to(gl.float32, bitcast=True)
                lidx = (ent >> 32).to(gl.int32)
                lk = gl.where(sel, _to_key(xv), 0)
                if total == K:
                    T_fin = (0 * L).to(gl.uint32)
                    neq_fin = 0 * L + _INT_MAX
                else:
                    T_fin, neq_fin = _kth_fast_2d(
                        lk, sel, K + 0 * L, hist, hist2d, scr, scr2, lst_small, W
                    )
                _emit_2d(lk, sel, lidx, xv, T_fin, neq_fin, out_row, val_row, scr, rr // 32, K, W, HAS_VALS)
            else:
                # Emit all `total` entries from lst64, then fill K - total ties == tt
                LR: gl.constexpr = gl.BlockedLayout([1, E_LST], [32, 1], [W, 1], [1, 0])
                rr = gl.arange(0, ROWS, layout=gl.SliceLayout(1, LR))
                ec = gl.arange(0, E_LST, layout=gl.SliceLayout(0, LR))
                lc = gl.convert_layout(cnt, gl.SliceLayout(1, LR))
                lwp = gl.convert_layout(wpre, gl.SliceLayout(1, LR))
                lj = ec[None, :] * 32 + (rr % 32)[:, None]
                slot = (rr // 32)[:, None] * CAPW + gl.minimum(lj, CAPW - 1)
                sel = lj < lc[:, None]
                ent = gl.reshape(lst64.gather(gl.reshape(slot, [slot.numel]), 0), slot.shape)
                xv = ent.to(gl.uint32).to(gl.float32, bitcast=True)
                lidx = (ent >> 32).to(gl.int32)
                opos = lwp[:, None] + lj
                gl.amd.gfx1250.buffer_store(lidx, out_row, opos, mask=sel)
                if HAS_VALS:
                    gl.amd.gfx1250.buffer_store(xv, val_row, opos, mask=sel)

                tneed = K - total
                found = 0 * L
                ch = 0 * L
                NCH = gl.cdiv(L, CH)
                while (ch < NCH) & (found < tneed):
                    idx = ch * CH + pos
                    valid = idx < L
                    x = gl.amd.gfx1250.buffer_load(seg_ptr, idx, mask=valid, other=float("nan"))
                    p = valid & (x == tt)
                    slot_t, wt_t = _chain(p.to(gl.int32), VPT)
                    gl.barrier()
                    wp_t, tot_t = _warp_exchange(scr, wt_t, wid, LV, W)
                    g = found + wp_t[:, None] + slot_t
                    keep_t = p & (g < tneed)
                    gl.amd.gfx1250.buffer_store(idx, out_row, total + g, mask=keep_t)
                    if HAS_VALS:
                        gl.amd.gfx1250.buffer_store(x, val_row, total + g, mask=keep_t)
                    found += tot_t
                    ch += 1
                if found < tneed:
                    gl.barrier()
                    _exact_stream_select(
                        seg_ptr, L, hist, hist2d, scr, scr2, out_row, val_row, K, VPT, W, HAS_VALS
                    )
        else:
            # Overflow or all-NaN sample -> exact 3-pass streaming radix select
            _exact_stream_select(
                seg_ptr, L, hist, hist2d, scr, scr2, out_row, val_row, K, VPT, W, HAS_VALS
            )


def run_proto(lg, ks, ke, out, vals=None, k=2048, vpt=8, capw=504, warp_junk=False, num_warps=8):
    rows, width = lg.shape
    vptr = out if vals is None else vals
    vstride = out.stride(0) if vals is None else vals.stride(0)
    has_vals = vals is not None
    if width <= 4096:
        return _topk_prefill_reg_kernel[(rows,)](
            lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
            K=k, N=4096, HAS_VALS=has_vals, num_warps=8,
        )
    if width <= 8192:
        return _topk_prefill_reg_kernel[(rows,)](
            lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
            K=k, N=8192, HAS_VALS=has_vals, num_warps=8,
        )
    return _topk_prefill_stream_kernel[(rows,)](
        lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
        K=k, VPT=vpt, CAPW=capw, TGT_NUM=24, RMIN=64, RANK_SIGMAS=5.0,
        WARP_JUNK=warp_junk, HAS_VALS=has_vals, num_warps=num_warps,
    )


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/workspace/moe_work/opt_1215/topk")
    from bench_suite import PREFILL_SHAPES, check_prefill_exact, time_op, HBM_BW, LAUNCH_FLOOR_US
    from op_tests.triton_tests.topk.test_topk_prefill_gluon import _logits, _check_row

    def isa_info(name, comp):
        asm = comp.asm.get("amdgcn", "")
        def get(p):
            m = re.search(p, asm)
            return m.group(1) if m else "?"
        vg = get(r"\.vgpr_count:\s+(\d+)")
        vs = get(r"\.vgpr_spill_count:\s+(\d+)")
        sg = get(r"\.sgpr_count:\s+(\d+)")
        ss = get(r"\.sgpr_spill_count:\s+(\d+)")
        nb = len(re.findall(r"\bs_barrier_wait\b", asm))
        print(
            f"  ISA {name:18s}: VGPR={vg:>3s} (spill={vs}) "
            f"SGPR={sg:>3s} (spill={ss}) LDS={comp.metadata.shared:>6d}B barriers={nb:>3d}"
        )

    dev = "cuda"
    # Stage (a)+(b): ISA + correctness across all adversarial distributions
    for N_test in (4096, 8192, 24576):
        lg = torch.randn((32, N_test), device=dev)
        ks = torch.zeros(32, dtype=torch.int32, device=dev)
        ke = torch.full((32,), N_test, dtype=torch.int32, device=dev)
        out = torch.empty((32, 2048), dtype=torch.int32, device=dev)
        vals = torch.empty((32, 2048), dtype=torch.float32, device=dev)
        t0 = time.time()
        c0 = run_proto(lg, ks, ke, out, None)
        torch.cuda.synchronize()
        print(f"compile N={N_test} no-vals: {time.time()-t0:.1f}s")
        isa_info(f"N{N_test}_noval", c0)
        assert check_prefill_exact(lg, ks, ke, out, None) == "OK"
        c1 = run_proto(lg, ks, ke, out, vals)
        torch.cuda.synchronize()
        isa_info(f"N{N_test}_val", c1)
        assert check_prefill_exact(lg, ks, ke, out, vals) == "OK"

    # Adversarial dists on both reg & stream + unaligned ks
    g = torch.Generator(device=dev).manual_seed(0)
    for dist in ("random", "relu_sparse", "zeros50", "bf16", "signed_zeros", "inf", "ascending", "recency", "few_values", "all_equal", "nan_rows"):
        for width in (4096, 8192, 24576):
            rows = 24
            x = _logits(dist, rows, width, g)
            ks = torch.randint(0, 17, (rows,), device=dev, generator=g).int()
            ke = torch.full((rows,), width, dtype=torch.int32, device=dev)
            ke[0] = ks[0] + 100
            ke[1] = ks[1] + 2048
            ke[2] = ks[2] + 2049
            out = torch.full((rows, 2048), -7, dtype=torch.int32, device=dev)
            vals = torch.full((rows, 2048), -9.0, dtype=torch.float32, device=dev)
            run_proto(x, ks, ke, out, vals)
            torch.cuda.synchronize()
            chk = check_prefill_exact(x, ks, ke, out, vals, sample_rows=rows)
            assert chk == "OK", f"FAIL {dist} width={width}: {chk}"
    print("ALL 33 ADVERSARIAL TESTS (WITH VALUES & UNALIGNED KS) PASSED!", flush=True)

    # Stage (c)+(d): 100 unsynced + CUDA graph
    lg = torch.randn((1149, 93504), device=dev)[:, :93500]
    ks = torch.zeros(1149, dtype=torch.int32, device=dev)
    ke = torch.arange(93500 - 1149 + 1, 93501, dtype=torch.int32, device=dev)
    out = torch.empty((1149, 2048), dtype=torch.int32, device=dev)
    for _ in range(100):
        run_proto(lg, ks, ke, out)
    torch.cuda.synchronize()
    assert check_prefill_exact(lg, ks, ke, out) == "OK"
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        run_proto(lg, ks, ke, out)
    for _ in range(10):
        gr.replay()
    torch.cuda.synchronize()
    assert check_prefill_exact(lg, ks, ke, out) == "OK"
    print("STAGE (c) 100 unsynced + STAGE (d) CUDA GRAPH PASSED!", flush=True)

    # Cold-L2 benchmark across ALL 14 prefill shapes
    flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
    print("\n=== PROTO PREFILL COLD-L2 BENCHMARK ===")
    print(f"{'tag':22s} {'M':>5s} {'ctx':>7s} {'med_us':>8s} {'min_us':>8s} {'roof_us':>8s} {'TB/s':>6s} {'%roof':>6s} {'chk'}")
    for M, ctx, layout, tag in PREFILL_SHAPES:
        g = torch.Generator(device=dev).manual_seed(42)
        cols = ((ctx + 255) // 256) * 256
        lg = torch.randn((M, cols), device=dev, generator=g)[:, :ctx]
        ks = torch.zeros(M, dtype=torch.int32, device=dev)
        ke = torch.arange(ctx - M + 1, ctx + 1, dtype=torch.int32, device=dev).clamp(min=1) if layout == "causal" else torch.full((M,), ctx, dtype=torch.int32, device=dev)
        out = torch.empty((M, 2048), dtype=torch.int32, device=dev)
        fn = lambda: run_proto(lg, ks, ke, out)
        fn()
        torch.cuda.synchronize()
        chk = check_prefill_exact(lg, ks, ke, out)
        med, mn = time_op(fn, flush, warmup=3, iters=12)
        byt = 4.0 * float((ke - ks).sum().item()) + 4.0 * M * 2048
        roof = max(LAUNCH_FLOOR_US, byt / HBM_BW * 1e6)
        print(f"{tag:22s} {M:5d} {ctx:7d} {med:8.2f} {mn:8.2f} {roof:8.2f} {byt/(med*1e-6)/1e12:6.2f} {100*roof/med:5.1f}% {chk}", flush=True)
