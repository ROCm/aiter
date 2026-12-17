"""v4 Gluon prefill top-k: O(V) register scan (no O(V^2) _chain!), no 4096-elem LDS scan, unmasked junk-bin hist, 1-shot tmin retry, 0 spills."""
import re
import sys
import time
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.standard import _sum_combine

sys.path.insert(0, "/workspace/moe_work/opt_1215/topk")
from proto_prefill import (
    HB, NBIN, NVB, _INT_MAX, _to_key, _unkey, _minmax_combine,
    _wred, _wscan_ex, _warp_exchange, _pick, _exact_stream_select,
)


@gluon.jit
def _chain_fast(packed, base=0):
    """O(V) warp-local exclusive prefix sum on 2D [ROWS, V] packed int32 using register axis=1 scan + _wscan_ex!"""
    incl = gl.associative_scan(packed, 1, _sum_combine)
    lane_tot = gl.sum(packed, axis=1)
    ex, wtot = _wscan_ex(lane_tot)
    return base + ex[:, None] + (incl - packed), wtot


@gluon.jit
def _hist_add_fast(hist, digit, cand, lane):
    """Zero-branch atomic histogram into 4096-entry hist (bins 0..2047, bank-free junk 2048+lane)."""
    # Per-lane first-bin aggregation to avoid bank conflicts on tied rows, NO mask= -> ZERO s_cbranch_execz!
    E: gl.constexpr = digit.shape[1]
    first = (gl.arange(0, E, layout=gl.SliceLayout(0, digit.type.layout)) == 0)[None, :]
    d0 = gl.max(gl.where(first, digit, -1), axis=1)[:, None]
    same = (digit == d0) & cand
    n0 = gl.sum(same.to(gl.int32), axis=1)[:, None]
    junk = NBIN + lane[:, None]
    use_first = first & (n0 > 0)
    use_other = (~first) & cand & (digit != d0)
    val = gl.where(use_first, n0, gl.where(use_other, 1, 0))
    off = gl.where(use_first, d0, gl.where(use_other, digit, junk))
    N: gl.constexpr = digit.numel
    hist.atomic_scatter_add(gl.reshape(val, [N]), gl.reshape(off, [N]), 0)


@gluon.jit
def _radix_select_fast(k, valid, need, lo, hi, hist, hist2d, scr, scr2, lane, W: gl.constexpr, LEVELS: gl.constexpr = 3):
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
            _hist_add_fast(hist, d, m, lane)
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
def _kth_fast_v4(k, valid, need, hist, hist2d, scr, scr2, lst_small, wid, lane, W: gl.constexpr):
    """Fast exact need-th largest of 2D [ROWS, E] keys k[valid]: 0-branch hist, 0-LDS-scan compact for <=64."""
    ROWS: gl.constexpr = 32 * W
    FEW: gl.constexpr = 64
    LV: gl.constexpr = gl.SliceLayout(1, k.type.layout)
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
            _hist_add_fast(hist, d, valid, lane)
            gl.barrier()
            b, above, cnt = _pick(hist2d, need, scr, scr2, W)
            nb = need - above
            inb = valid & (d == b)
            if cnt == nb:
                inb1 = gl.convert_layout(gl.reshape(inb, [k.numel]), L1D, assert_trivial=True)
                T = gl.min(gl.where(inb1, k1, 0xFFFFFFFF), axis=0)
                neq = nb * 0 + _INT_MAX
            elif cnt <= FEW:
                # O(V) warp-local compact + 1 _warp_exchange (ZERO 4096-elem LDS associative_scan!)
                f = inb.to(gl.int32)
                lpos, wt = _chain_fast(f)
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
                    T, neq = _radix_select_fast(k, inb, nb, blo, bhi, hist, hist2d, scr, scr2, lane, W, 3)
        else:
            T, neq = _radix_select_fast(k, valid, need, kmin, kmax, hist, hist2d, scr, scr2, lane, W, 3)
    return T, neq


@gluon.jit
def _emit_fast(k, valid, idx, x_val, T, neq, out_row, val_row, scr, wid, K: gl.constexpr, W: gl.constexpr, HAS_VALS: gl.constexpr):
    """Single packed O(V) register scan + 1 _warp_exchange -> wide buffer_store!"""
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
    gl.amd.gfx1250.buffer_store(idx, out_row, pos, mask=keep & (pos < K))
    if HAS_VALS:
        gl.amd.gfx1250.buffer_store(x_val, val_row, pos, mask=keep & (pos < K))


@gluon.jit
def _compact4_x4_fast(
    x0, x1, x2, x3, idx0, idx1, idx2, idx3, tt, cnt, lst64, wid, lane,
    CAPW: gl.constexpr, WARP_JUNK: gl.constexpr,
):
    """Compact four [ROWS, 4] chunks using O(V) register scan + ONE _wscan_ex!"""
    m0 = x0 > tt
    m1 = x1 > tt
    m2 = x2 > tt
    m3 = x3 > tt
    m0i, m1i, m2i, m3i = m0.to(gl.int32), m1.to(gl.int32), m2.to(gl.int32), m3.to(gl.int32)
    i0 = gl.associative_scan(m0i, 1, _sum_combine)
    i1 = gl.associative_scan(m1i, 1, _sum_combine)
    i2 = gl.associative_scan(m2i, 1, _sum_combine)
    i3 = gl.associative_scan(m3i, 1, _sum_combine)
    p0, p1, p2, p3 = i0 - m0i, i1 - m1i, i2 - m2i, i3 - m3i
    n0 = gl.sum(m0i, axis=1)
    n1 = gl.sum(m1i, axis=1)
    n2 = gl.sum(m2i, axis=1)
    n3 = gl.sum(m3i, axis=1)
    ex, tot = _wscan_ex(n0 + n1 + n2 + n3)
    b0 = wid * CAPW + cnt + ex
    b1 = b0 + n0
    b2 = b1 + n1
    b3 = b2 + n2
    if WARP_JUNK:
        junk = lst64.shape[0] - 64 + wid[:, None]
    else:
        junk = lst64.shape[0] - 64 + lane[:, None]
    cap_hi = (wid * CAPW + (CAPW - 1))[:, None]
    e0 = x0.to(gl.uint32, bitcast=True).to(gl.int64) | (idx0.to(gl.int64) << 32)
    d0 = gl.where(m0, gl.minimum(b0[:, None] + p0, cap_hi), junk)
    lst64.scatter(gl.reshape(e0, [e0.numel]), gl.reshape(d0, [d0.numel]), 0)
    e1 = x1.to(gl.uint32, bitcast=True).to(gl.int64) | (idx1.to(gl.int64) << 32)
    d1 = gl.where(m1, gl.minimum(b1[:, None] + p1, cap_hi), junk)
    lst64.scatter(gl.reshape(e1, [e1.numel]), gl.reshape(d1, [d1.numel]), 0)
    e2 = x2.to(gl.uint32, bitcast=True).to(gl.int64) | (idx2.to(gl.int64) << 32)
    d2 = gl.where(m2, gl.minimum(b2[:, None] + p2, cap_hi), junk)
    lst64.scatter(gl.reshape(e2, [e2.numel]), gl.reshape(d2, [d2.numel]), 0)
    e3 = x3.to(gl.uint32, bitcast=True).to(gl.int64) | (idx3.to(gl.int64) << 32)
    d3 = gl.where(m3, gl.minimum(b3[:, None] + p3, cap_hi), junk)
    lst64.scatter(gl.reshape(e3, [e3.numel]), gl.reshape(d3, [d3.numel]), 0)
    return cnt + tot


@gluon.jit
def _topk_prefill_reg_v4(
    logits_ptr, ks_ptr, ke_ptr, out_ptr, val_ptr,
    stride0, out_stride0, val_stride0,
    K: gl.constexpr, N: gl.constexpr, VEC: gl.constexpr, HAS_VALS: gl.constexpr, num_warps: gl.constexpr,
):
    """Single-pass in-register prefill top-k for width <= N (4K/8K)."""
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
        hist = gl.allocate_shared_memory(gl.int32, [2 * NBIN], SL)
        hist.slice(0, NBIN).store(gl.zeros([NBIN], gl.int32, gl.BlockedLayout([NBIN // ROWS], [32], [W], [0])))
        hist2d = hist.reshape([2 * ROWS, NBIN // ROWS]).slice(0, ROWS)
        scr = gl.allocate_shared_memory(gl.int32, [W], SL)
        scr2 = gl.allocate_shared_memory(gl.int32, [4], SL)
        lst_small = gl.allocate_shared_memory(gl.int32, [128], SL)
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
        rr = gl.arange(0, ROWS, layout=gl.SliceLayout(1, L2))
        wid = rr // 32
        lane = rr % 32
        gl.barrier()
        T, neq = _kth_fast_v4(kx, valid, K + 0 * L, hist, hist2d, scr, scr2, lst_small, wid, lane, W)
        _emit_fast(kx, valid, idx, x, T, neq, out_row, val_row, scr, wid, K, W, HAS_VALS)


@gluon.jit
def _reduce_lst_v4(
    lst64, cnt, total, hist, hist2d, scr, scr2, lst_small, out_row, val_row,
    K: gl.constexpr, CAPW: gl.constexpr, E_LST: gl.constexpr, W: gl.constexpr, HAS_VALS: gl.constexpr,
):
    ROWS: gl.constexpr = 32 * W
    LR: gl.constexpr = gl.BlockedLayout([1, E_LST], [32, 1], [W, 1], [1, 0])
    rr = gl.arange(0, ROWS, layout=gl.SliceLayout(1, LR))
    ec = gl.arange(0, E_LST, layout=gl.SliceLayout(0, LR))
    wid = rr // 32
    lane = rr % 32
    lc = gl.convert_layout(cnt, gl.SliceLayout(1, LR))
    lj = ec[None, :] * 32 + lane[:, None]
    slot = wid[:, None] * CAPW + gl.minimum(lj, CAPW - 1)
    sel = lj < lc[:, None]
    ent = gl.reshape(lst64.gather(gl.reshape(slot, [slot.numel]), 0), slot.shape)
    xv = ent.to(gl.uint32).to(gl.float32, bitcast=True)
    lidx = (ent >> 32).to(gl.int32)
    lk = gl.where(sel, _to_key(xv), 0)
    if total == K:
        T_fin = (0 * total).to(gl.uint32)
        neq_fin = 0 * total + _INT_MAX
    else:
        T_fin, neq_fin = _kth_fast_v4(
            lk, sel, K + 0 * total, hist, hist2d, scr, scr2, lst_small, wid, lane, W
        )
    _emit_fast(lk, sel, lidx, xv, T_fin, neq_fin, out_row, val_row, scr, wid, K, W, HAS_VALS)


@gluon.jit
def _stream_pass(rptr, ks, ke, ks4, tt, lst64, r, c4, wid, lane, CAPW: gl.constexpr, WARP_JUNK: gl.constexpr, W: gl.constexpr):
    ROWS: gl.constexpr = 32 * W
    CH: gl.constexpr = ROWS * 16
    LV: gl.constexpr = r.type.layout
    gv = r * 4
    vo = gv[:, None] + c4[None, :]
    cnt = gl.zeros([ROWS], gl.int32, LV)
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
        cnt = _compact4_x4_fast(
            x0, x1, x2, x3, i0 - ks, i1 - ks, i2 - ks, i3 - ks,
            tt, cnt, lst64, wid, lane, CAPW, WARP_JUNK,
        )
    return cnt


@gluon.jit
def _topk_prefill_stream_v4(
    logits_ptr, ks_ptr, ke_ptr, out_ptr, val_ptr,
    stride0, out_stride0, val_stride0,
    K: gl.constexpr, CAPW: gl.constexpr,
    RMIN: gl.constexpr, RANK_SIGMAS: gl.constexpr,
    VEC: gl.constexpr, WARP_JUNK: gl.constexpr, HAS_VALS: gl.constexpr, num_warps: gl.constexpr,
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
        LST64_N: gl.constexpr = 4096 if W * CAPW + 64 <= 4096 else 8192
        lst64 = gl.allocate_shared_memory(gl.int64, [LST64_N], SL)
        hist = gl.allocate_shared_memory(gl.int32, [2 * NBIN], SL)
        hist2d = hist.reshape([2 * ROWS, NBIN // ROWS]).slice(0, ROWS)
        scr = gl.allocate_shared_memory(gl.int32, [W], SL)
        scr2 = gl.allocate_shared_memory(gl.int32, [4], SL)
        lst_small = gl.allocate_shared_memory(gl.int32, [128], SL)

        # ---- 1. Sample 256*8 = 2048 values (2x b128/lane) + register bisection ----
        r = gl.arange(0, ROWS, layout=LV)
        c4 = gl.arange(0, 4, layout=gl.SliceLayout(0, X4))
        wid = r // 32
        lane = r % 32
        sbase = gl.multiple_of(((lane * W + wid) * ((L - 8) // (ROWS - 1))) & ~3, 4)
        sx0 = gl.amd.gfx1250.buffer_load(rptr, ks4 + sbase[:, None] + c4[None, :])
        sx1 = gl.amd.gfx1250.buffer_load(rptr, ks4 + (sbase + 4)[:, None] + c4[None, :])
        hist.slice(0, NBIN).store(gl.zeros([NBIN], gl.int32, gl.BlockedLayout([NBIN // ROWS], [32], [W], [0])))
        sx0 = gl.where((ks4 + sbase[:, None] + c4[None, :] >= ks) & (ks4 + sbase[:, None] + c4[None, :] < ke), sx0, float("nan"))
        sx1 = gl.where((ks4 + sbase[:, None] + 4 + c4[None, :] >= ks) & (ks4 + sbase[:, None] + 4 + c4[None, :] < ke), sx1, float("nan"))

        NSW: gl.constexpr = 32 * 8
        pw = gl.fdiv((K * NSW) + 0.0 * L, L.to(gl.float32))
        vw = pw * (1.0 / W) - pw * gl.fdiv(K + 0.0 * L, L.to(gl.float32)) * (1.0 / W)
        sw = vw * gl.rsqrt(gl.maximum(vw, 1e-12))
        # Target slightly tighter for CAPW=504 (safe up to ~32K), generous for CAPW=1016
        cap_tgt = gl.fdiv((W * (CAPW - 128) * NSW) + 0.0 * L, L.to(gl.float32))
        rankw = gl.minimum((pw + RANK_SIGMAS * sw).to(gl.int32) + 1, gl.maximum(cap_tgt.to(gl.int32), 1))
        allrow = rankw >= NSW
        rankw = gl.minimum(gl.maximum(rankw, max(RMIN // W, 1)), NSW)

        lo = gl.maximum(_wred(gl.minimum(gl.min(sx0, axis=1), gl.min(sx1, axis=1)), "min"), -3.0e38)
        hi = gl.minimum(_wred(gl.maximum(gl.max(sx0, axis=1), gl.max(sx1, axis=1)), "max"), 3.0e38)
        clo = (lo * 0.0).to(gl.int32) + NSW
        chi = clo * 0
        for _ in gl.static_range(NVB):
            mid = lo * 0.5 + hi * 0.5
            c = _wred(
                gl.sum((sx0 >= mid[:, None]).to(gl.int32), axis=1)
                + gl.sum((sx1 >= mid[:, None]).to(gl.int32), axis=1),
                "add",
            )
            ok = c >= rankw
            lo = gl.where(ok, mid, lo)
            hi = gl.where(ok, hi, mid)
            clo = gl.where(ok, c, clo)
            chi = gl.where(ok, chi, c)
        lo = lo + (hi - lo) * gl.fdiv(
            (clo - rankw).to(gl.float32), gl.maximum(clo - chi, 1).to(gl.float32)
        )
        scr.scatter(lo.to(gl.int32, bitcast=True), wid, 0)
        gl.barrier()
        wt = scr.load(gl.BlockedLayout([W], [32], [W], [0])).to(gl.float32, bitcast=True)
        tmean = gl.sum(wt * (1.0 / W), axis=0)
        tmin = gl.min(wt, axis=0)
        tkey = gl.where(allrow, (0 * L).to(gl.uint32) + 0x007FFFFF, _to_key(tmean))
        tkey = gl.where(tkey > 0, tkey - 1, tkey)
        tret = _to_key(tmin)
        tret = gl.where(tret > 0, tret - 1, tret)

        # ---- 2. Barrier-free coalesced b128 streaming (+ 1-shot tmin retry if underK!) ----
        cnt = gl.zeros([ROWS], gl.int32, LV)
        wpre = gl.zeros([ROWS], gl.int32, LV)
        total = 0 * L
        max_cnt = 0 * L
        tt = _unkey(tkey)
        if tkey > 0:
            cnt = _stream_pass(rptr, ks, ke, ks4, tt, lst64, r, c4, wid, lane, CAPW, WARP_JUNK, W)
            gl.barrier()
            wpre, total = _warp_exchange(scr, cnt, wid, LV, W)
            max_cnt = gl.max(cnt, axis=0)
            gl.barrier()
            # Rare underK: 1-shot retry with lower tmin (avoids 4-pass exact fallback!)
            if (total < K) & (max_cnt <= CAPW) & (tret < tkey) & (tret > 0):
                tkey = tret
                tt = _unkey(tkey)
                cnt = _stream_pass(rptr, ks, ke, ks4, tt, lst64, r, c4, wid, lane, CAPW, WARP_JUNK, W)
                gl.barrier()
                wpre, total = _warp_exchange(scr, cnt, wid, LV, W)
                max_cnt = gl.max(cnt, axis=0)
                gl.barrier()

        # ---- 3. Fast select from LDS list ----
        if (tkey > 0) & (max_cnt <= CAPW):
            E_LST: gl.constexpr = (CAPW + 31) // 32
            if total >= K:
                _reduce_lst_v4(lst64, cnt, total, hist, hist2d, scr, scr2, lst_small, out_row, val_row, K, CAPW, E_LST, W, HAS_VALS)
            else:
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
                    _exact_stream_select(
                        rptr + ks, L, hist, hist2d, scr, scr2, out_row, val_row, K, 8, W, HAS_VALS
                    )
        else:
            _exact_stream_select(
                rptr + ks, L, hist, hist2d, scr, scr2, out_row, val_row, K, 8, W, HAS_VALS
            )


def run_v4(lg, ks, ke, out, vals=None, k=2048, warp_junk=True, wpe=8):
    rows, width = lg.shape
    vptr = out if vals is None else vals
    vstride = out.stride(0) if vals is None else vals.stride(0)
    has_vals = vals is not None
    vec = 4 if lg.stride(0) % 4 == 0 else 1
    if width <= 4096:
        return _topk_prefill_reg_v4[(rows,)](
            lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
            K=k, N=4096, VEC=vec, HAS_VALS=has_vals, num_warps=8, waves_per_eu=wpe,
        )
    if width <= 8192:
        return _topk_prefill_reg_v4[(rows,)](
            lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
            K=k, N=8192, VEC=vec, HAS_VALS=has_vals, num_warps=16, waves_per_eu=wpe,
        )
    # CAPW=504 for <=64K (only 16 slots/lane -> 0 spills!), CAPW=760 or 1016 for >64K
    capw = 504 if width <= 65536 else 1016
    rmin = 32 if width <= 65536 else 48
    return _topk_prefill_stream_v4[(rows,)](
        lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
        K=k, CAPW=capw, RMIN=rmin, RANK_SIGMAS=5.0,
        VEC=vec, WARP_JUNK=warp_junk, HAS_VALS=has_vals, num_warps=8, waves_per_eu=wpe,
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
        nb = len(re.findall(r"\bs_barrier_wait\b", asm))
        print(
            f"  ISA {name:18s}: VGPR={get(r'\.vgpr_count:\s+(\d+)'):>3s} "
            f"(spill={get(r'\.vgpr_spill_count:\s+(\d+)')}) "
            f"SGPR={get(r'\.sgpr_count:\s+(\d+)'):>3s} "
            f"(spill={get(r'\.sgpr_spill_count:\s+(\d+)')}) "
            f"LDS={comp.metadata.shared:>6d}B b128={b128:>2d} bar={nb:>2d}",
            flush=True,
        )

    for N_test, nm in ((4096, "reg4k"), (8192, "reg8k"), (32768, "str_c504"), (93500, "str_c1016")):
        lg = torch.randn((32, ((N_test + 255) // 256) * 256), device=dev)[:, :N_test]
        ks = torch.zeros(32, dtype=torch.int32, device=dev)
        ke = torch.full((32,), N_test, dtype=torch.int32, device=dev)
        out = torch.empty((32, 2048), dtype=torch.int32, device=dev)
        c = run_v4(lg, ks, ke, out, wpe=8)
        torch.cuda.synchronize()
        assert check_prefill_exact(lg, ks, ke, out) == "OK"
        isa_info(nm, c)

    flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
    print("\n=== V4 PREFILL COLD-L2 (O(V) scan, 0-branch hist, tmin retry, wpe=8) ===")
    print(f"{'tag':22s} {'M':>5s} {'ctx':>7s} {'med_us':>8s} {'min_us':>8s} {'roof_us':>8s} {'TB/s':>6s} {'%roof':>6s} {'chk'}")
    for M, ctx, layout, tag in PREFILL_SHAPES:
        g = torch.Generator(device=dev).manual_seed(42)
        cols = ((ctx + 255) // 256) * 256
        lg = torch.randn((M, cols), device=dev, generator=g)[:, :ctx]
        ks = torch.zeros(M, dtype=torch.int32, device=dev)
        ke = torch.arange(ctx - M + 1, ctx + 1, dtype=torch.int32, device=dev).clamp(min=1) if layout == "causal" else torch.full((M,), ctx, dtype=torch.int32, device=dev)
        out = torch.empty((M, 2048), dtype=torch.int32, device=dev)
        fn = lambda: run_v4(lg, ks, ke, out, wpe=8)
        fn()
        torch.cuda.synchronize()
        chk = check_prefill_exact(lg, ks, ke, out)
        med, mn = time_op(fn, flush, warmup=3, iters=12)
        byt = 4.0 * float((ke - ks).sum().item()) + 4.0 * M * 2048
        roof = max(LAUNCH_FLOOR_US, byt / HBM_BW * 1e6)
        print(f"{tag:22s} {M:5d} {ctx:7d} {med:8.2f} {mn:8.2f} {roof:8.2f} {byt/(med*1e-6)/1e12:6.2f} {100*roof/med:5.1f}% {chk}", flush=True)
