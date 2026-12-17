"""v5 Gluon prefill top-k:
1. Coalesced 128B cache-line sampling (8x fewer HBM txns: 32us -> ~4us!)
2. Fused max_val in stream (0 kmin/kmax reduction!)
3. Lean NBIN=1024, FEW=32 (4 cmp/lane!), masked hist, LDS-coalesced b128 emit!
4. Separate 32-bit lst_v / lst_i (keeps CAPW=1016 at <=96 VGPRs, 0 VGPR/SGPR spills!)
"""
import re
import sys
import time
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.standard import _sum_combine

sys.path.insert(0, "/workspace/moe_work/opt_1215/topk")
from proto_prefill import NVB, _INT_MAX, _to_key, _unkey, _minmax_combine, _wred, _wscan_ex, _warp_exchange

HB = gl.constexpr(10)  # 1024 bins (4 KB LDS, BPT=4 at W=8 -> 2x faster zero & _pick!)
NBIN = gl.constexpr(1 << 10)


@gluon.jit
def _chain_fast(packed, base=0):
    incl = gl.associative_scan(packed, 1, _sum_combine)
    lane_tot = gl.sum(packed, axis=1)
    ex, wtot = _wscan_ex(lane_tot)
    return base + ex[:, None] + (incl - packed), wtot


@gluon.jit
def _pick10(hv, need, scr, scr2, W: gl.constexpr):
    """Pick bin holding need-th largest in 1024-bin histogram hv [ROWS, BPT]; zeroes hv."""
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
    sinc = wtot - ex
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
def _hist_add_masked(hist, digit, cand):
    """Per-lane first-bin aggregated masked atomic histogram (avoids junk writes & bank conflicts)."""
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
def _radix_select10(k, valid, need, lo, hi, hist, hist2d, scr, scr2, W: gl.constexpr, LEVELS: gl.constexpr = 4):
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
            _hist_add_masked(hist, d, m)
            gl.barrier()
            b, above, cnt = _pick10(hist2d, need, scr, scr2, W)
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
def _kth_fast_v5(k, valid, need, kmin, kmax, hist, hist2d, scr, scr2, lst_small, wid, lane, W: gl.constexpr):
    """Fast exact need-th largest of 2D [ROWS, E] keys k[valid] given bounds [kmin, kmax]."""
    ROWS: gl.constexpr = 32 * W
    FEW: gl.constexpr = 32
    LV: gl.constexpr = gl.SliceLayout(1, k.type.layout)
    L1D: gl.constexpr = gl.BlockedLayout([k.numel // ROWS], [32], [W], [0])
    k1 = gl.convert_layout(gl.reshape(k, [k.numel]), L1D, assert_trivial=True)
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
            _hist_add_masked(hist, d, valid)
            gl.barrier()
            b, above, cnt = _pick10(hist2d, need, scr, scr2, W)
            nb = need - above
            inb = valid & (d == b)
            if cnt == nb:
                inb1 = gl.convert_layout(gl.reshape(inb, [k.numel]), L1D, assert_trivial=True)
                T = gl.min(gl.where(inb1, k1, 0xFFFFFFFF), axis=0)
                neq = nb * 0 + _INT_MAX
            elif cnt <= FEW:
                lpos, wt = _chain_fast(inb.to(gl.int32))
                gl.barrier()
                wp, _tot = _warp_exchange(scr, wt, wid, LV, W)
                gpos = wp[:, None] + lpos
                dst = gl.where(inb, gpos, FEW + lane[:, None])
                lst_small.scatter(
                    gl.reshape(k.to(gl.int32, bitcast=True), [k.numel]),
                    gl.reshape(dst, [k.numel]),
                    0,
                )
                gl.barrier()
                # 32x32 rank tile across 256 threads = ONLY 4 comparisons per thread!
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
                inb1 = gl.convert_layout(gl.reshape(inb, [k.numel]), L1D, assert_trivial=True)
                blo, bhi = gl.reduce(
                    (gl.where(inb1, k1, 0xFFFFFFFF), gl.where(inb1, k1, 0)), 0, _minmax_combine
                )
                if blo == bhi:
                    T = blo
                    neq = nb
                else:
                    T, neq = _radix_select10(k, inb, nb, blo, bhi, hist, hist2d, scr, scr2, W, 3)
        else:
            T, neq = _radix_select10(k, valid, need, kmin, kmax, hist, hist2d, scr, scr2, W, 4)
    return T, neq


@gluon.jit
def _emit_coalesced(
    k, valid, idx, x_val, T, neq, ob_i, ob_v, out_row, val_row, scr, wid,
    K: gl.constexpr, W: gl.constexpr, HAS_VALS: gl.constexpr,
):
    """Compact kept entries into LDS ob_i[/ob_v] and issue coalesced wide buffer_store_b128!"""
    ROWS: gl.constexpr = 32 * W
    LV: gl.constexpr = gl.SliceLayout(1, k.type.layout)
    gt = valid & (k > T)
    eq = valid & (k == T)
    packed = gt.to(gl.int32) | (eq.to(gl.int32) << 16)
    ex, wtot = _chain_fast(packed)
    gl.barrier()
    wp, tpk = _warp_exchange(scr, wtot, wid, LV, W)
    above = tpk & 0xFFFF
    need_eq = gl.minimum(neq, gl.maximum(K - above, 0))
    gpos = (wp & 0xFFFF)[:, None] + (ex & 0xFFFF)
    epos = (wp >> 16)[:, None] + (ex >> 16)
    keep = gt | (eq & (epos < need_eq))
    pos = gl.where(gt, gpos, above + epos)
    # Scatter to LDS ob_i (size >= K + 64, junk slot K + wid)
    dst = gl.where(keep & (pos < K), pos, K + wid[:, None])
    ob_i.scatter(gl.reshape(idx, [idx.numel]), gl.reshape(dst, [idx.numel]), 0)
    if HAS_VALS:
        ob_v.scatter(gl.reshape(x_val, [x_val.numel]), gl.reshape(dst, [x_val.numel]), 0)
    gl.barrier()
    # Coalesced wide buffer_store_b128 (K / ROWS elements per lane!)
    LK: gl.constexpr = gl.BlockedLayout([max(K // ROWS, 1)], [32], [W], [0])
    i = gl.arange(0, K, layout=LK)
    gl.amd.gfx1250.buffer_store(ob_i.slice(0, K).load(LK), out_row, i)
    if HAS_VALS:
        gl.amd.gfx1250.buffer_store(ob_v.slice(0, K).load(LK), val_row, i)


@gluon.jit
def _exact_stream10(
    seg_ptr, L, hist, hist2d, scr, scr2, out_row, val_row,
    K: gl.constexpr, VPT: gl.constexpr, W: gl.constexpr, HAS_VALS: gl.constexpr,
):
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
    for lvl in gl.static_range(4):
        if done == 0:
            e = (((hi - lo) >> 1).to(gl.int32).to(gl.float32).to(gl.int32, bitcast=True) >> 23) - 125
            s = gl.maximum(e - HB, 0)
            for base in range(0, L, CH):
                idx = base + pos
                valid = idx < L
                x = gl.amd.gfx1250.buffer_load(seg_ptr, idx, mask=valid, other=float("nan"))
                kx = _to_key(x)
                m = valid & (kx >= lo) & (kx <= hi)
                _hist_add_masked(hist, ((kx - lo) >> s).to(gl.int32), m)
            gl.barrier()
            b, above, cnt = _pick10(hist2d, need, scr, scr2, W)
            need = need - above
            lo = lo + (b.to(gl.uint32) << s)
            top = lo + ((1 << s) - 1).to(gl.uint32)
            hi = gl.minimum(hi, gl.where(top < lo, ~(lo * 0), top))
            if cnt == need:
                done = 0 * L + 1
            elif (s == 0) | (lo == hi):
                done = 0 * L + 1
                neq = need
    ng_tot = 0 * L
    ne_tot = 0 * L
    for base in range(0, L, CH):
        idx = base + pos
        valid = idx < L
        x = gl.amd.gfx1250.buffer_load(seg_ptr, idx, mask=valid, other=float("nan"))
        kx = _to_key(x)
        gt = valid & (kx > lo)
        eq = valid & (kx == lo)
        packed = gt.to(gl.int32) | (eq.to(gl.int32) << 16)
        ex, wtot = _chain_fast(packed)
        gl.barrier()
        wp, tpk = _warp_exchange(scr, wtot, wid, LV, W)
        gp = ng_tot + (wp & 0xFFFF)[:, None] + (ex & 0xFFFF)
        ep = ne_tot + (wp >> 16)[:, None] + (ex >> 16)
        wpos = gl.where(gt, gp, K - 1 - ep)
        keep = (gt & (gp < K)) | (eq & (ep < neq) & (wpos >= 0))
        gl.amd.gfx1250.buffer_store(idx, out_row, wpos, mask=keep)
        if HAS_VALS:
            gl.amd.gfx1250.buffer_store(x, val_row, wpos, mask=keep)
        ng_tot += tpk & 0xFFFF
        ne_tot += tpk >> 16


@gluon.jit
def _topk_prefill_reg_v5(
    logits_ptr, ks_ptr, ke_ptr, out_ptr, val_ptr,
    stride0, out_stride0, val_stride0,
    K: gl.constexpr, N: gl.constexpr, VEC: gl.constexpr, HAS_VALS: gl.constexpr, num_warps: gl.constexpr,
):
    """Single-pass in-register prefill top-k (NBIN=1024, FEW=32, coalesced b128 emit)."""
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    E: gl.constexpr = N // ROWS
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    OL: gl.constexpr = gl.BlockedLayout([max(K // ROWS, 1)], [32], [W], [0])
    row = gl.program_id(0)
    ks = gl.load(ks_ptr + row)
    ke = gl.maximum(gl.load(ke_ptr + row), ks)
    L = ke - ks
    out_row = out_ptr + row.to(gl.int64) * out_stride0
    val_row = val_ptr + row.to(gl.int64) * val_stride0
    if VEC == 4:
        rptr = logits_ptr + row.to(gl.int64) * gl.multiple_of(stride0, 4)
        ks4 = gl.multiple_of(ks & ~3, 4)
    else:
        rptr = logits_ptr + row.to(gl.int64) * stride0
        ks4 = ks
    if L <= K:
        i = gl.arange(0, K, layout=OL)
        gl.amd.gfx1250.buffer_store(gl.where(i < L, i, -1), out_row, i)
        if HAS_VALS:
            v = gl.amd.gfx1250.buffer_load(rptr, ks + i, mask=i < L, other=float("-inf"))
            gl.amd.gfx1250.buffer_store(v, val_row, i)
    else:
        hist = gl.allocate_shared_memory(gl.int32, [NBIN], SL)
        hist.store(gl.zeros([NBIN], gl.int32, gl.BlockedLayout([NBIN // ROWS], [32], [W], [0])))
        hist2d = hist.reshape([ROWS, NBIN // ROWS])
        scr = gl.allocate_shared_memory(gl.int32, [W], SL)
        scr2 = gl.allocate_shared_memory(gl.int32, [4], SL)
        lst_small = gl.allocate_shared_memory(gl.int32, [64], SL)
        ob_i = gl.allocate_shared_memory(gl.int32, [2 * K], SL)
        ob_v = gl.allocate_shared_memory(gl.float32, [2 * K if HAS_VALS else 4], SL)

        X2: gl.constexpr = gl.BlockedLayout([E // 4, 4], [32, 1], [W, 1], [1, 0])
        L2: gl.constexpr = gl.BlockedLayout([1, E], [32, 1], [W, 1], [1, 0])
        gv = gl.arange(0, N // 4, layout=gl.SliceLayout(1, X2)) * 4
        vo = gv[:, None] + gl.arange(0, 4, layout=gl.SliceLayout(0, X2))[None, :]
        off2 = ks4 + vo
        x2 = gl.amd.gfx1250.buffer_load(rptr, off2, mask=(ks4 + gv < ke)[:, None], other=float("-inf"))
        x = gl.convert_layout(gl.reshape(x2, [ROWS, E]), L2, assert_trivial=True)
        abs_idx = gl.convert_layout(gl.reshape(off2, [ROWS, E]), L2, assert_trivial=True)
        valid = (abs_idx >= ks) & (abs_idx < ke)
        idx = abs_idx - ks
        kx = _to_key(x)
        L1D: gl.constexpr = gl.BlockedLayout([N // ROWS], [32], [W], [0])
        k1 = gl.convert_layout(gl.reshape(kx, [N]), L1D, assert_trivial=True)
        v1 = gl.convert_layout(gl.reshape(valid, [N]), L1D, assert_trivial=True)
        kmin, kmax = gl.reduce((gl.where(v1, k1, 0xFFFFFFFF), gl.where(v1, k1, 0)), 0, _minmax_combine)
        rr = gl.arange(0, ROWS, layout=gl.SliceLayout(1, L2))
        wid = rr // 32
        lane = rr % 32
        gl.barrier()
        T, neq = _kth_fast_v5(kx, valid, K + 0 * L, kmin, kmax, hist, hist2d, scr, scr2, lst_small, wid, lane, W)
        _emit_coalesced(kx, valid, idx, x, T, neq, ob_i, ob_v, out_row, val_row, scr, wid, K, W, HAS_VALS)


@gluon.jit
def _compact4_x4_split(
    x0, x1, x2, x3, idx0, idx1, idx2, idx3, tt, cnt, vmax, lst_v, lst_i, wid,
    CAPW: gl.constexpr,
):
    """Compact four [ROWS, 4] chunks into SEPARATE 32-bit lst_v & lst_i (WARP_JUNK) + track vmax!"""
    m0 = x0 > tt
    m1 = x1 > tt
    m2 = x2 > tt
    m3 = x3 > tt
    # Track max finite/inf value among kept entries (free while waiting on HBM!)
    vmax = gl.maximum(vmax, gl.max(gl.where(m0, x0, vmax[:, None]), axis=1))
    vmax = gl.maximum(vmax, gl.max(gl.where(m1, x1, vmax[:, None]), axis=1))
    vmax = gl.maximum(vmax, gl.max(gl.where(m2, x2, vmax[:, None]), axis=1))
    vmax = gl.maximum(vmax, gl.max(gl.where(m3, x3, vmax[:, None]), axis=1))
    m0i, m1i, m2i, m3i = m0.to(gl.int32), m1.to(gl.int32), m2.to(gl.int32), m3.to(gl.int32)
    p0 = gl.associative_scan(m0i, 1, _sum_combine) - m0i
    p1 = gl.associative_scan(m1i, 1, _sum_combine) - m1i
    p2 = gl.associative_scan(m2i, 1, _sum_combine) - m2i
    p3 = gl.associative_scan(m3i, 1, _sum_combine) - m3i
    n0, n1, n2, n3 = gl.sum(m0i, axis=1), gl.sum(m1i, axis=1), gl.sum(m2i, axis=1), gl.sum(m3i, axis=1)
    ex, tot = _wscan_ex(n0 + n1 + n2 + n3)
    b0 = wid * CAPW + cnt + ex
    b1 = b0 + n0
    b2 = b1 + n1
    b3 = b2 + n2
    junk = lst_v.shape[0] - 64 + wid[:, None]
    cap_hi = (wid * CAPW + (CAPW - 1))[:, None]
    # Separate 32-bit scatters (ds_store_b32: half LDS bandwidth per store vs b64, and lets _reduce_lst load ONLY lst_v!)
    d0 = gl.where(m0, gl.minimum(b0[:, None] + p0, cap_hi), junk)
    lst_v.scatter(gl.reshape(x0.to(gl.int32, bitcast=True), [x0.numel]), gl.reshape(d0, [x0.numel]), 0)
    lst_i.scatter(gl.reshape(idx0, [idx0.numel]), gl.reshape(d0, [idx0.numel]), 0)
    d1 = gl.where(m1, gl.minimum(b1[:, None] + p1, cap_hi), junk)
    lst_v.scatter(gl.reshape(x1.to(gl.int32, bitcast=True), [x1.numel]), gl.reshape(d1, [x1.numel]), 0)
    lst_i.scatter(gl.reshape(idx1, [idx1.numel]), gl.reshape(d1, [idx1.numel]), 0)
    d2 = gl.where(m2, gl.minimum(b2[:, None] + p2, cap_hi), junk)
    lst_v.scatter(gl.reshape(x2.to(gl.int32, bitcast=True), [x2.numel]), gl.reshape(d2, [x2.numel]), 0)
    lst_i.scatter(gl.reshape(idx2, [idx2.numel]), gl.reshape(d2, [idx2.numel]), 0)
    d3 = gl.where(m3, gl.minimum(b3[:, None] + p3, cap_hi), junk)
    lst_v.scatter(gl.reshape(x3.to(gl.int32, bitcast=True), [x3.numel]), gl.reshape(d3, [x3.numel]), 0)
    lst_i.scatter(gl.reshape(idx3, [idx3.numel]), gl.reshape(d3, [idx3.numel]), 0)
    return cnt + tot, vmax


@gluon.jit
def _stream_pass_v5(rptr, ks, ke, ks4, tt, lst_v, lst_i, r, c4, wid, CAPW: gl.constexpr, W: gl.constexpr):
    ROWS: gl.constexpr = 32 * W
    CH: gl.constexpr = ROWS * 16
    LV: gl.constexpr = r.type.layout
    gv = r * 4
    vo = gv[:, None] + c4[None, :]
    cnt = gl.zeros([ROWS], gl.int32, LV)
    vmax = gl.zeros([ROWS], gl.float32, LV) + tt
    span_len = ke - ks4
    for c0 in range(0, span_len, CH):
        c0a = gl.multiple_of(ks4 + c0, 4)
        o0 = gl.multiple_of(c0a + 0 * ROWS * 4, 4)
        o1 = gl.multiple_of(c0a + 1 * ROWS * 4, 4)
        o2 = gl.multiple_of(c0a + 2 * ROWS * 4, 4)
        o3 = gl.multiple_of(c0a + 3 * ROWS * 4, 4)
        x0 = gl.amd.gfx1250.buffer_load(rptr, o0 + vo, mask=(o0 + gv < ke)[:, None], other=float("nan"))
        x1 = gl.amd.gfx1250.buffer_load(rptr, o1 + vo, mask=(o1 + gv < ke)[:, None], other=float("nan"))
        x2 = gl.amd.gfx1250.buffer_load(rptr, o2 + vo, mask=(o2 + gv < ke)[:, None], other=float("nan"))
        x3 = gl.amd.gfx1250.buffer_load(rptr, o3 + vo, mask=(o3 + gv < ke)[:, None], other=float("nan"))
        i0, i1, i2, i3 = o0 + vo, o1 + vo, o2 + vo, o3 + vo
        if (o0 < ks) | (o3 + ROWS * 4 > ke):
            x0 = gl.where((i0 >= ks) & (i0 < ke), x0, float("nan"))
            x1 = gl.where((i1 >= ks) & (i1 < ke), x1, float("nan"))
            x2 = gl.where((i2 >= ks) & (i2 < ke), x2, float("nan"))
            x3 = gl.where((i3 >= ks) & (i3 < ke), x3, float("nan"))
        cnt, vmax = _compact4_x4_split(
            x0, x1, x2, x3, i0 - ks, i1 - ks, i2 - ks, i3 - ks,
            tt, cnt, vmax, lst_v, lst_i, wid, CAPW,
        )
    return cnt, vmax


@gluon.jit
def _reduce_split_v5(
    lst_v, lst_i, cnt, total, tkey, kmax, hist, hist2d, scr, scr2, lst_small, out_row, val_row,
    K: gl.constexpr, CAPW: gl.constexpr, E_LST: gl.constexpr, W: gl.constexpr, HAS_VALS: gl.constexpr,
):
    """Low-VGPR list reduction: loads ONLY lst_v for selection, reloads lst_i ONLY for emit!"""
    ROWS: gl.constexpr = 32 * W
    LR: gl.constexpr = gl.BlockedLayout([1, E_LST], [32, 1], [W, 1], [1, 0])
    LV: gl.constexpr = gl.SliceLayout(1, LR)
    rr = gl.arange(0, ROWS, layout=LV)
    ec = gl.arange(0, E_LST, layout=gl.SliceLayout(0, LR))
    wid = rr // 32
    lane = rr % 32
    lc = gl.convert_layout(cnt, LV)
    lj = ec[None, :] * 32 + lane[:, None]
    slot = wid[:, None] * CAPW + gl.minimum(lj, CAPW - 1)
    sel = lj < lc[:, None]
    xv = gl.reshape(lst_v.gather(gl.reshape(slot, [slot.numel]), 0), slot.shape).to(gl.float32, bitcast=True)
    lk = gl.where(sel, _to_key(xv), 0)
    if total == K:
        T_fin = (0 * total).to(gl.uint32)
        neq_fin = 0 * total + _INT_MAX
    else:
        # kmin = tkey (exact lower bound of all list entries!), kmax = fused stream max!
        T_fin, neq_fin = _kth_fast_v5(
            lk, sel, K + 0 * total, tkey, kmax, hist, hist2d, scr, scr2, lst_small, wid, lane, W
        )
    # Emit: reload lst_i ONLY here so lidx wasn't live across _kth_fast_v5!
    gt = sel & (lk > T_fin)
    eq = sel & (lk == T_fin)
    packed = gt.to(gl.int32) | (eq.to(gl.int32) << 16)
    ex, wtot = _chain_fast(packed)
    gl.barrier()
    wp, tpk = _warp_exchange(scr, wtot, wid, LV, W)
    above = tpk & 0xFFFF
    need_eq = gl.minimum(neq_fin, gl.maximum(K - above, 0))
    gpos = (wp & 0xFFFF)[:, None] + (ex & 0xFFFF)
    epos = (wp >> 16)[:, None] + (ex >> 16)
    keep = gt | (eq & (epos < need_eq))
    pos = gl.where(gt, gpos, above + epos)
    lidx = gl.reshape(lst_i.gather(gl.reshape(slot, [slot.numel]), 0), slot.shape)
    # Reuse lst_i[0:K] as coalesced output buffer AFTER barrier! Wait: lst_i was just read, so 1 barrier lets us reuse lst_i & lst_v!
    gl.barrier()
    dst = gl.where(keep & (pos < K), pos, K + wid[:, None])
    lst_i.scatter(gl.reshape(lidx, [lidx.numel]), gl.reshape(dst, [lidx.numel]), 0)
    if HAS_VALS:
        lst_v.scatter(gl.reshape(xv.to(gl.int32, bitcast=True), [xv.numel]), gl.reshape(dst, [xv.numel]), 0)
    gl.barrier()
    LK: gl.constexpr = gl.BlockedLayout([max(K // ROWS, 1)], [32], [W], [0])
    i = gl.arange(0, K, layout=LK)
    gl.amd.gfx1250.buffer_store(lst_i.slice(0, K).load(LK), out_row, i)
    if HAS_VALS:
        gl.amd.gfx1250.buffer_store(lst_v.slice(0, K).load(LK).to(gl.float32, bitcast=True), val_row, i)


@gluon.jit
def _topk_prefill_stream_v5(
    logits_ptr, ks_ptr, ke_ptr, out_ptr, val_ptr,
    stride0, out_stride0, val_stride0,
    K: gl.constexpr, CAPW: gl.constexpr,
    RMIN: gl.constexpr, RANK_SIGMAS: gl.constexpr,
    SAMPLE_CL_PER_WARP: gl.constexpr,  # 4 -> 1024 samples (4KB!), 8 -> 2048 samples (8KB!)
    VEC: gl.constexpr, HAS_VALS: gl.constexpr, num_warps: gl.constexpr,
):
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    X4: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [W, 1], [1, 0])
    LV: gl.constexpr = gl.SliceLayout(1, X4)
    OL: gl.constexpr = gl.BlockedLayout([max(K // ROWS, 1)], [32], [W], [0])
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])

    row = gl.program_id(0)
    ks = gl.load(ks_ptr + row)
    ke = gl.maximum(gl.load(ke_ptr + row), ks)
    L = ke - ks
    out_row = out_ptr + row.to(gl.int64) * out_stride0
    val_row = val_ptr + row.to(gl.int64) * val_stride0
    if VEC == 4:
        rptr = logits_ptr + row.to(gl.int64) * gl.multiple_of(stride0, 4)
        ks4 = gl.multiple_of(ks & ~3, 4)
    else:
        rptr = logits_ptr + row.to(gl.int64) * stride0
        ks4 = ks

    if L <= K:
        i = gl.arange(0, K, layout=OL)
        gl.amd.gfx1250.buffer_store(gl.where(i < L, i, -1), out_row, i)
        if HAS_VALS:
            v = gl.amd.gfx1250.buffer_load(rptr, ks + i, mask=i < L, other=float("-inf"))
            gl.amd.gfx1250.buffer_store(v, val_row, i)
    else:
        LST_N: gl.constexpr = 4096 if W * CAPW + 64 <= 4096 else 8192
        lst_v = gl.allocate_shared_memory(gl.int32, [LST_N], SL)
        lst_i = gl.allocate_shared_memory(gl.int32, [LST_N], SL)
        hist = gl.allocate_shared_memory(gl.int32, [NBIN], SL)
        hist2d = hist.reshape([ROWS, NBIN // ROWS])
        scr = gl.allocate_shared_memory(gl.int32, [W], SL)
        scr_max = gl.allocate_shared_memory(gl.int32, [W], SL)
        scr2 = gl.allocate_shared_memory(gl.int32, [4], SL)
        lst_small = gl.allocate_shared_memory(gl.int32, [64], SL)

        # ---- 1. COALESCED 128B cache-line sampling (8 lanes x 4 floats = 1 full cache line!) ----
        r = gl.arange(0, ROWS, layout=LV)
        c4 = gl.arange(0, 4, layout=gl.SliceLayout(0, X4))
        wid = r // 32
        lane = r % 32
        # 4 groups of 8 lanes per warp -> 4*W (or 8*W) full 128B cache lines evenly spaced across [ks, ke)!
        grp = lane // 8       # 0..3
        in_cl = (lane % 8) * 4  # 0,4,8,...,28 (32 contiguous floats = 128B!)
        NCL: gl.constexpr = SAMPLE_CL_PER_WARP * W
        step = ((L - 32) // (NCL - 1)) & ~3
        cl0 = grp * W + wid
        sbase0 = gl.multiple_of(cl0 * step + in_cl, 4)
        sx0 = gl.amd.gfx1250.buffer_load(rptr, ks4 + sbase0[:, None] + c4[None, :])
        if SAMPLE_CL_PER_WARP == 8:
            cl1 = (grp + 4) * W + wid
            sbase1 = gl.multiple_of(cl1 * step + in_cl, 4)
            sx1 = gl.amd.gfx1250.buffer_load(rptr, ks4 + sbase1[:, None] + c4[None, :])
        hist.store(gl.zeros([NBIN], gl.int32, gl.BlockedLayout([NBIN // ROWS], [32], [W], [0])))

        sx0 = gl.where((ks4 + sbase0[:, None] + c4[None, :] >= ks) & (ks4 + sbase0[:, None] + c4[None, :] < ke), sx0, float("nan"))
        if SAMPLE_CL_PER_WARP == 8:
            sx1 = gl.where((ks4 + sbase1[:, None] + c4[None, :] >= ks) & (ks4 + sbase1[:, None] + c4[None, :] < ke), sx1, float("nan"))

        NSW: gl.constexpr = SAMPLE_CL_PER_WARP * 32
        pw = gl.fdiv((K * NSW) + 0.0 * L, L.to(gl.float32))
        vw = pw * (1.0 / W) - pw * gl.fdiv(K + 0.0 * L, L.to(gl.float32)) * (1.0 / W)
        sw = vw * gl.rsqrt(gl.maximum(vw, 1e-12))
        cap_tgt = gl.fdiv((W * (CAPW - 128) * NSW) + 0.0 * L, L.to(gl.float32))
        rankw = gl.minimum((pw + RANK_SIGMAS * sw).to(gl.int32) + 1, gl.maximum(cap_tgt.to(gl.int32), 1))
        allrow = rankw >= NSW
        rankw = gl.minimum(gl.maximum(rankw, max(RMIN // W, 1)), NSW)

        if SAMPLE_CL_PER_WARP == 8:
            lo = gl.maximum(_wred(gl.minimum(gl.min(sx0, axis=1), gl.min(sx1, axis=1)), "min"), -3.0e38)
            hi = gl.minimum(_wred(gl.maximum(gl.max(sx0, axis=1), gl.max(sx1, axis=1)), "max"), 3.0e38)
        else:
            lo = gl.maximum(_wred(gl.min(sx0, axis=1), "min"), -3.0e38)
            hi = gl.minimum(_wred(gl.max(sx0, axis=1), "max"), 3.0e38)
        clo = (lo * 0.0).to(gl.int32) + NSW
        chi = clo * 0
        for _ in gl.static_range(NVB):
            mid = lo * 0.5 + hi * 0.5
            if SAMPLE_CL_PER_WARP == 8:
                c = _wred(gl.sum((sx0 >= mid[:, None]).to(gl.int32), axis=1) + gl.sum((sx1 >= mid[:, None]).to(gl.int32), axis=1), "add")
            else:
                c = _wred(gl.sum((sx0 >= mid[:, None]).to(gl.int32), axis=1), "add")
            ok = c >= rankw
            lo = gl.where(ok, mid, lo)
            hi = gl.where(ok, hi, mid)
            clo = gl.where(ok, c, clo)
            chi = gl.where(ok, chi, c)
        lo = lo + (hi - lo) * gl.fdiv((clo - rankw).to(gl.float32), gl.maximum(clo - chi, 1).to(gl.float32))
        scr.scatter(lo.to(gl.int32, bitcast=True), wid, 0)
        gl.barrier()
        wt = scr.load(gl.BlockedLayout([W], [32], [W], [0])).to(gl.float32, bitcast=True)
        tmean = gl.sum(wt * (1.0 / W), axis=0)
        tmin = gl.min(wt, axis=0)
        tkey = gl.where(allrow, (0 * L).to(gl.uint32) + 0x007FFFFF, _to_key(tmean))
        tkey = gl.where(tkey > 0, tkey - 1, tkey)
        tret = _to_key(tmin)
        tret = gl.where(tret > 0, tret - 1, tret)

        # ---- 2. Barrier-free coalesced b128 streaming + fused vmax ----
        cnt = gl.zeros([ROWS], gl.int32, LV)
        wpre = gl.zeros([ROWS], gl.int32, LV)
        total = 0 * L
        max_cnt = 0 * L
        kmax = tkey
        tt = _unkey(tkey)
        if tkey > 0:
            cnt, vmax = _stream_pass_v5(rptr, ks, ke, ks4, tt, lst_v, lst_i, r, c4, wid, CAPW, W)
            scr_max.scatter(_to_key(_wred(vmax, "max")).to(gl.int32, bitcast=True), wid, 0)
            gl.barrier()
            wpre, total = _warp_exchange(scr, cnt, wid, LV, W)
            kmax = gl.max(scr_max.load(gl.BlockedLayout([W], [32], [W], [0])).to(gl.uint32, bitcast=True), axis=0)
            max_cnt = gl.max(cnt, axis=0)
            gl.barrier()
            if (total < K) & (max_cnt <= CAPW) & (tret < tkey) & (tret > 0):
                tkey = tret
                tt = _unkey(tkey)
                cnt, vmax = _stream_pass_v5(rptr, ks, ke, ks4, tt, lst_v, lst_i, r, c4, wid, CAPW, W)
                scr_max.scatter(_to_key(_wred(vmax, "max")).to(gl.int32, bitcast=True), wid, 0)
                gl.barrier()
                wpre, total = _warp_exchange(scr, cnt, wid, LV, W)
                kmax = gl.max(scr_max.load(gl.BlockedLayout([W], [32], [W], [0])).to(gl.uint32, bitcast=True), axis=0)
                max_cnt = gl.max(cnt, axis=0)
                gl.barrier()

        # ---- 3. Fast low-VGPR select + coalesced b128 emit ----
        if (tkey > 0) & (max_cnt <= CAPW):
            E_LST: gl.constexpr = (CAPW + 31) // 32
            if total >= K:
                _reduce_split_v5(
                    lst_v, lst_i, cnt, total, tkey, kmax, hist, hist2d, scr, scr2, lst_small,
                    out_row, val_row, K, CAPW, E_LST, W, HAS_VALS,
                )
            else:
                LR: gl.constexpr = gl.BlockedLayout([1, E_LST], [32, 1], [W, 1], [1, 0])
                rr = gl.arange(0, ROWS, layout=gl.SliceLayout(1, LR))
                ec = gl.arange(0, E_LST, layout=gl.SliceLayout(0, LR))
                lc = gl.convert_layout(cnt, gl.SliceLayout(1, LR))
                lwp = gl.convert_layout(wpre, gl.SliceLayout(1, LR))
                lj = ec[None, :] * 32 + (rr % 32)[:, None]
                slot = (rr // 32)[:, None] * CAPW + gl.minimum(lj, CAPW - 1)
                sel = lj < lc[:, None]
                lidx = gl.reshape(lst_i.gather(gl.reshape(slot, [slot.numel]), 0), slot.shape)
                opos = lwp[:, None] + lj
                gl.amd.gfx1250.buffer_store(lidx, out_row, opos, mask=sel)
                if HAS_VALS:
                    xv = gl.reshape(lst_v.gather(gl.reshape(slot, [slot.numel]), 0), slot.shape).to(gl.float32, bitcast=True)
                    gl.amd.gfx1250.buffer_store(xv, val_row, opos, mask=sel)
                tneed = K - total
                found = 0 * L
                c0 = 0 * L
                gv = r * 4
                vo = gv[:, None] + c4[None, :]
                span_len = ke - ks4
                while (c0 < span_len) & (found < tneed):
                    o0 = gl.multiple_of(ks4 + c0, 4)
                    x0 = gl.amd.gfx1250.buffer_load(rptr, o0 + vo, mask=(o0 + gv < ke)[:, None], other=float("nan"))
                    i0 = o0 + vo
                    p = (i0 >= ks) & (i0 < ke) & (x0 == tt)
                    slot_t, wt_t = _chain_fast(p.to(gl.int32))
                    gl.barrier()
                    wp_t, tot_t = _warp_exchange(scr, wt_t, wid, LV, W)
                    g = found + wp_t[:, None] + slot_t
                    keep_t = p & (g < tneed)
                    gl.amd.gfx1250.buffer_store(i0 - ks, out_row, total + g, mask=keep_t)
                    if HAS_VALS:
                        gl.amd.gfx1250.buffer_store(x0, val_row, total + g, mask=keep_t)
                    found += tot_t
                    c0 += ROWS * 4
                if found < tneed:
                    gl.barrier()
                    _exact_stream10(
                        rptr + ks, L, hist, hist2d, scr, scr2, out_row, val_row, K, 8, W, HAS_VALS
                    )
        else:
            _exact_stream10(
                rptr + ks, L, hist, hist2d, scr, scr2, out_row, val_row, K, 8, W, HAS_VALS
            )


def run_v5(lg, ks, ke, out, vals=None, k=2048, wpe=8):
    rows, width = lg.shape
    vptr = out if vals is None else vals
    vstride = out.stride(0) if vals is None else vals.stride(0)
    has_vals = vals is not None
    vec = 4 if lg.stride(0) % 4 == 0 else 1
    if width <= 4096:
        return _topk_prefill_reg_v5[(rows,)](
            lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
            K=k, N=4096, VEC=vec, HAS_VALS=has_vals, num_warps=8, waves_per_eu=wpe,
        )
    if width <= 8192:
        return _topk_prefill_reg_v5[(rows,)](
            lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
            K=k, N=8192, VEC=vec, HAS_VALS=has_vals, num_warps=8, waves_per_eu=wpe,
        )
    if width <= 32768:
        return _topk_prefill_stream_v5[(rows,)](
            lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
            K=k, CAPW=504, RMIN=32, RANK_SIGMAS=5.0, SAMPLE_CL_PER_WARP=4,
            VEC=vec, HAS_VALS=has_vals, num_warps=8, waves_per_eu=wpe,
        )
    return _topk_prefill_stream_v5[(rows,)](
        lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
        K=k, CAPW=1016, RMIN=48, RANK_SIGMAS=5.0, SAMPLE_CL_PER_WARP=8,
        VEC=vec, HAS_VALS=has_vals, num_warps=8, waves_per_eu=wpe,
    )


if __name__ == "__main__":
    from bench_suite import PREFILL_SHAPES, check_prefill_exact, time_op, HBM_BW, LAUNCH_FLOOR_US
    dev = "cuda"

    def isa_info(name, comp):
        asm = comp.asm.get("amdgcn", "")
        def get(p):
            m = re.search(p, asm)
            return m.group(1) if m else "?"
        b128 = len(re.findall(r"\bbuffer_load_b128\b", asm))
        sb128 = len(re.findall(r"\bbuffer_store_b128\b", asm))
        nb = len(re.findall(r"\bs_barrier_wait\b", asm))
        print(
            f"  ISA {name:18s}: VGPR={get(r'\.vgpr_count:\s+(\d+)'):>3s} "
            f"(spill={get(r'\.vgpr_spill_count:\s+(\d+)')}) "
            f"SGPR={get(r'\.sgpr_count:\s+(\d+)'):>3s} "
            f"(spill={get(r'\.sgpr_spill_count:\s+(\d+)')}) "
            f"LDS={comp.metadata.shared:>6d}B ld128={b128:>2d} st128={sb128:>2d} bar={nb:>2d}",
            flush=True,
        )

    for N_test, nm in ((4096, "reg4k"), (8192, "reg8k"), (16384, "str_c504_s1k"), (93500, "str_c1016_s2k")):
        lg = torch.randn((32, ((N_test + 255) // 256) * 256), device=dev)[:, :N_test]
        ks = torch.zeros(32, dtype=torch.int32, device=dev)
        ke = torch.full((32,), N_test, dtype=torch.int32, device=dev)
        out = torch.empty((32, 2048), dtype=torch.int32, device=dev)
        c = run_v5(lg, ks, ke, out, wpe=8)
        torch.cuda.synchronize()
        assert check_prefill_exact(lg, ks, ke, out) == "OK"
        isa_info(nm, c)

    flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
    print("\n=== V5 PREFILL COLD-L2 (Coalesced CL sample + fused vmax + NBIN=1024 FEW=32 + split lst_v/lst_i + b128 emit) ===")
    print(f"{'tag':22s} {'M':>5s} {'ctx':>7s} {'med_us':>8s} {'min_us':>8s} {'roof_us':>8s} {'TB/s':>6s} {'%roof':>6s} {'chk'}")
    for M, ctx, layout, tag in PREFILL_SHAPES:
        g = torch.Generator(device=dev).manual_seed(42)
        cols = ((ctx + 255) // 256) * 256
        lg = torch.randn((M, cols), device=dev, generator=g)[:, :ctx]
        ks = torch.zeros(M, dtype=torch.int32, device=dev)
        ke = torch.arange(ctx - M + 1, ctx + 1, dtype=torch.int32, device=dev).clamp(min=1) if layout == "causal" else torch.full((M,), ctx, dtype=torch.int32, device=dev)
        out = torch.empty((M, 2048), dtype=torch.int32, device=dev)
        fn = lambda: run_v5(lg, ks, ke, out, wpe=8)
        fn()
        torch.cuda.synchronize()
        chk = check_prefill_exact(lg, ks, ke, out)
        med, mn = time_op(fn, flush, warmup=3, iters=12)
        byt = 4.0 * float((ke - ks).sum().item()) + 4.0 * M * 2048
        roof = max(LAUNCH_FLOOR_US, byt / HBM_BW * 1e6)
        print(f"{tag:22s} {M:5d} {ctx:7d} {med:8.2f} {mn:8.2f} {roof:8.2f} {byt/(med*1e-6)/1e12:6.2f} {100*roof/med:5.1f}% {chk}", flush=True)
