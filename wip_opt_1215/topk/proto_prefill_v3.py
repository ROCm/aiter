"""v3 Gluon prefill top-k: TRUE buffer_load_b128 (15.4 TB/s pattern), VPT=16, 0 spills, 0 overflows, fast reg<=8K."""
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
    _wred, _wscan_ex, _chain, _warp_exchange, _pick, _hist_add_2d,
    _radix_select_2d, _kth_fast_2d, _emit_2d, _exact_stream_select,
)


@gluon.jit
def _compact4_x2(x0, x1, idx0, idx1, tt, cnt, lst64, wid, lane, CAPW: gl.constexpr, WARP_JUNK: gl.constexpr):
    """Compact two [ROWS, 4] float4 chunks into warp's LDS list with ONE warp scan (V=8)."""
    # Pack [ROWS, 4] + [ROWS, 4] via 2x V=4 lane counts -> ONE _wscan_ex!
    m0 = x0 > tt
    m1 = x1 > tt
    LP: gl.constexpr = m0.type.layout
    c4 = gl.arange(0, 4, layout=gl.SliceLayout(0, LP))[None, :]
    m0i = m0.to(gl.int32)
    m1i = m1.to(gl.int32)
    # Per-lane prefix within x0 (0..3) and x1 (0..3)
    p0 = gl.zeros_like(m0i)
    p1 = gl.zeros_like(m1i)
    for k in gl.static_range(3):
        p0 += gl.where(c4 > k, gl.sum(gl.where(c4 == k, m0i, 0), axis=1)[:, None], 0)
        p1 += gl.where(c4 > k, gl.sum(gl.where(c4 == k, m1i, 0), axis=1)[:, None], 0)
    n0 = gl.sum(gl.where(c4 == 3, p0 + m0i, 0), axis=1)
    n1 = gl.sum(gl.where(c4 == 3, p1 + m1i, 0), axis=1)
    ex, tot = _wscan_ex(n0 + n1)
    base = wid * CAPW + cnt + ex
    s0 = base[:, None] + p0
    s1 = (base + n0)[:, None] + p1
    if WARP_JUNK:
        junk = lst64.shape[0] - 64 + wid[:, None]
    else:
        junk = lst64.shape[0] - 64 + lane[:, None]
    cap_hi = (wid * CAPW + (CAPW - 1))[:, None]
    e0 = x0.to(gl.uint32, bitcast=True).to(gl.int64) | (idx0.to(gl.int64) << 32)
    e1 = x1.to(gl.uint32, bitcast=True).to(gl.int64) | (idx1.to(gl.int64) << 32)
    d0 = gl.where(m0, gl.minimum(s0, cap_hi), junk)
    d1 = gl.where(m1, gl.minimum(s1, cap_hi), junk)
    lst64.scatter(gl.reshape(e0, [e0.numel]), gl.reshape(d0, [d0.numel]), 0)
    lst64.scatter(gl.reshape(e1, [e1.numel]), gl.reshape(d1, [d1.numel]), 0)
    return cnt + tot


@gluon.jit
def _compact4_x4(
    x0, x1, x2, x3, idx0, idx1, idx2, idx3, tt, cnt, lst64, wid, lane,
    CAPW: gl.constexpr, WARP_JUNK: gl.constexpr,
):
    """Compact four [ROWS, 4] float4 chunks (VPT=16!) with ONE single warp scan!"""
    m0 = x0 > tt
    m1 = x1 > tt
    m2 = x2 > tt
    m3 = x3 > tt
    LP: gl.constexpr = m0.type.layout
    c4 = gl.arange(0, 4, layout=gl.SliceLayout(0, LP))[None, :]
    m0i, m1i, m2i, m3i = m0.to(gl.int32), m1.to(gl.int32), m2.to(gl.int32), m3.to(gl.int32)
    p0 = gl.zeros_like(m0i)
    p1 = gl.zeros_like(m1i)
    p2 = gl.zeros_like(m2i)
    p3 = gl.zeros_like(m3i)
    for k in gl.static_range(3):
        p0 += gl.where(c4 > k, gl.sum(gl.where(c4 == k, m0i, 0), axis=1)[:, None], 0)
        p1 += gl.where(c4 > k, gl.sum(gl.where(c4 == k, m1i, 0), axis=1)[:, None], 0)
        p2 += gl.where(c4 > k, gl.sum(gl.where(c4 == k, m2i, 0), axis=1)[:, None], 0)
        p3 += gl.where(c4 > k, gl.sum(gl.where(c4 == k, m3i, 0), axis=1)[:, None], 0)
    n0 = gl.sum(gl.where(c4 == 3, p0 + m0i, 0), axis=1)
    n1 = gl.sum(gl.where(c4 == 3, p1 + m1i, 0), axis=1)
    n2 = gl.sum(gl.where(c4 == 3, p2 + m2i, 0), axis=1)
    n3 = gl.sum(gl.where(c4 == 3, p3 + m3i, 0), axis=1)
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
def _topk_prefill_reg_v3(
    logits_ptr, ks_ptr, ke_ptr, out_ptr, val_ptr,
    stride0, out_stride0, val_stride0,
    K: gl.constexpr, N: gl.constexpr, VEC: gl.constexpr, HAS_VALS: gl.constexpr, num_warps: gl.constexpr,
):
    """Single-pass in-register prefill top-k with TRUE buffer_load_b128 for width <= N (4K/8K)."""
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
        lst_small = gl.allocate_shared_memory(gl.int32, [128], SL)
        # 2D [N // 4, 4] blocked layout -> TRUE buffer_load_b128!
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
        gl.barrier()
        T, neq = _kth_fast_2d(kx, valid, K + 0 * L, hist, hist2d, scr, scr2, lst_small, W)
        rr = gl.arange(0, ROWS, layout=gl.SliceLayout(1, L2))
        _emit_2d(kx, valid, idx, x, T, neq, out_row, val_row, scr, rr // 32, K, W, HAS_VALS)


@gluon.jit
def _reduce_lst(
    lst64, cnt, total, hist, hist2d, scr, scr2, lst_small, out_row, val_row,
    K: gl.constexpr, CAPW: gl.constexpr, E_LST: gl.constexpr, W: gl.constexpr, HAS_VALS: gl.constexpr,
):
    ROWS: gl.constexpr = 32 * W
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
        T_fin = (0 * total).to(gl.uint32)
        neq_fin = 0 * total + _INT_MAX
    else:
        T_fin, neq_fin = _kth_fast_2d(
            lk, sel, K + 0 * total, hist, hist2d, scr, scr2, lst_small, W
        )
    _emit_2d(lk, sel, lidx, xv, T_fin, neq_fin, out_row, val_row, scr, rr // 32, K, W, HAS_VALS)


@gluon.jit
def _topk_prefill_stream_v3(
    logits_ptr, ks_ptr, ke_ptr, out_ptr, val_ptr,
    stride0, out_stride0, val_stride0,
    K: gl.constexpr, VPT: gl.constexpr, CAPW: gl.constexpr,
    RMIN: gl.constexpr, RANK_SIGMAS: gl.constexpr,
    VEC: gl.constexpr, WARP_JUNK: gl.constexpr, HAS_VALS: gl.constexpr, num_warps: gl.constexpr,
):
    """Barrier-free coalesced buffer_load_b128 streaming prefill top-k + fast value-bin list select."""
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    CH: gl.constexpr = ROWS * VPT
    X4: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [W, 1], [1, 0])
    LV: gl.constexpr = gl.SliceLayout(1, X4)
    LS: gl.constexpr = gl.BlockedLayout([1, 8], [32, 1], [W, 1], [1, 0])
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
        hist = gl.allocate_shared_memory(gl.int32, [NBIN], SL)
        hist2d = hist.reshape([ROWS, NBIN // ROWS])
        scr = gl.allocate_shared_memory(gl.int32, [W], SL)
        scr2 = gl.allocate_shared_memory(gl.int32, [4], SL)
        lst_small = gl.allocate_shared_memory(gl.int32, [128], SL)

        # ---- 1. Sample 256*8 = 2048 values with wide buffer_load_b128 (2 per lane) ----
        r = gl.arange(0, ROWS, layout=LV)
        c4 = gl.arange(0, 4, layout=gl.SliceLayout(0, X4))
        wid = r // 32
        lane = r % 32
        # Stride across [ks, ke - 8] in multiples of 4 -> 2x buffer_load_b128!
        sbase = gl.multiple_of(((lane * W + wid) * ((L - 8) // (ROWS - 1))) & ~3, 4)
        sx0 = gl.amd.gfx1250.buffer_load(rptr, ks4 + sbase[:, None] + c4[None, :])
        sx1 = gl.amd.gfx1250.buffer_load(rptr, ks4 + (sbase + 4)[:, None] + c4[None, :])
        # Zero hist while sample loads are in flight!
        hist.store(gl.zeros([NBIN], gl.int32, gl.BlockedLayout([NBIN // ROWS], [32], [W], [0])))

        # Mask out-of-range sample edge (only possible if ks was unaligned)
        sx0 = gl.where((ks4 + sbase[:, None] + c4[None, :] >= ks) & (ks4 + sbase[:, None] + c4[None, :] < ke), sx0, float("nan"))
        sx1 = gl.where((ks4 + sbase[:, None] + 4 + c4[None, :] >= ks) & (ks4 + sbase[:, None] + 4 + c4[None, :] < ke), sx1, float("nan"))

        NSW: gl.constexpr = 32 * 8
        pw = gl.fdiv((K * NSW) + 0.0 * L, L.to(gl.float32))
        vw = pw * (1.0 / W) - pw * gl.fdiv(K + 0.0 * L, L.to(gl.float32)) * (1.0 / W)
        sw = vw * gl.rsqrt(gl.maximum(vw, 1e-12))
        # No tight 1.5*pw cap: guarantee >= 5.5 sigma above K so underK == 0!
        rankw = (pw + RANK_SIGMAS * sw).to(gl.int32) + 1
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
        tkey = gl.where(allrow, (0 * L).to(gl.uint32) + 0x007FFFFF, _to_key(tmean))
        tkey = gl.where(tkey > 0, tkey - 1, tkey)
        tt = _unkey(tkey)

        # ---- 2. Barrier-free coalesced buffer_load_b128 streaming (VPT=16: 4x b128/iter!) ----
        gv = r * 4
        vo = gv[:, None] + c4[None, :]
        cnt = gl.zeros([ROWS], gl.int32, LV)
        if tkey > 0:
            span_len = ke - ks4
            for c0 in range(0, span_len, CH):
                c0a = gl.multiple_of(ks4 + c0, 4)
                o0 = gl.multiple_of(c0a + 0 * ROWS * 4, 4)
                o1 = gl.multiple_of(c0a + 1 * ROWS * 4, 4)
                if VPT == 16:
                    o2 = gl.multiple_of(c0a + 2 * ROWS * 4, 4)
                    o3 = gl.multiple_of(c0a + 3 * ROWS * 4, 4)
                    # Issue ALL 4 b128 loads together for maximum HBM MLP (15.4 TB/s pattern!)
                    x0 = gl.amd.gfx1250.buffer_load(rptr, o0 + vo, mask=(o0 + gv < ke)[:, None], other=float("nan"))
                    x1 = gl.amd.gfx1250.buffer_load(rptr, o1 + vo, mask=(o1 + gv < ke)[:, None], other=float("nan"))
                    x2 = gl.amd.gfx1250.buffer_load(rptr, o2 + vo, mask=(o2 + gv < ke)[:, None], other=float("nan"))
                    x3 = gl.amd.gfx1250.buffer_load(rptr, o3 + vo, mask=(o3 + gv < ke)[:, None], other=float("nan"))
                    i0 = o0 + vo
                    i1 = o1 + vo
                    i2 = o2 + vo
                    i3 = o3 + vo
                    if (o0 < ks) | (o3 + ROWS * 4 > ke):
                        x0 = gl.where((i0 >= ks) & (i0 < ke), x0, float("nan"))
                        x1 = gl.where((i1 >= ks) & (i1 < ke), x1, float("nan"))
                        x2 = gl.where((i2 >= ks) & (i2 < ke), x2, float("nan"))
                        x3 = gl.where((i3 >= ks) & (i3 < ke), x3, float("nan"))
                    cnt = _compact4_x4(
                        x0, x1, x2, x3, i0 - ks, i1 - ks, i2 - ks, i3 - ks,
                        tt, cnt, lst64, wid, lane, CAPW, WARP_JUNK,
                    )
                else:
                    x0 = gl.amd.gfx1250.buffer_load(rptr, o0 + vo, mask=(o0 + gv < ke)[:, None], other=float("nan"))
                    x1 = gl.amd.gfx1250.buffer_load(rptr, o1 + vo, mask=(o1 + gv < ke)[:, None], other=float("nan"))
                    i0 = o0 + vo
                    i1 = o1 + vo
                    if (o0 < ks) | (o1 + ROWS * 4 > ke):
                        x0 = gl.where((i0 >= ks) & (i0 < ke), x0, float("nan"))
                        x1 = gl.where((i1 >= ks) & (i1 < ke), x1, float("nan"))
                    cnt = _compact4_x2(
                        x0, x1, i0 - ks, i1 - ks, tt, cnt, lst64, wid, lane, CAPW, WARP_JUNK
                    )

        gl.barrier()
        wpre, total = _warp_exchange(scr, cnt, wid, LV, W)
        max_cnt = gl.max(cnt, axis=0)
        gl.barrier()

        # ---- 3. Fast select from LDS list ----
        if (tkey > 0) & (max_cnt <= CAPW):
            if total >= K:
                if (CAPW > 512) & (max_cnt <= 512):
                    _reduce_lst(lst64, cnt, total, hist, hist2d, scr, scr2, lst_small, out_row, val_row, K, CAPW, 16, W, HAS_VALS)
                else:
                    _reduce_lst(lst64, cnt, total, hist, hist2d, scr, scr2, lst_small, out_row, val_row, K, CAPW, (CAPW + 31) // 32, W, HAS_VALS)
            else:
                E_LST: gl.constexpr = (CAPW + 31) // 32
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
                span_len = ke - ks4
                while (c0 < span_len) & (found < tneed):
                    o0 = gl.multiple_of(ks4 + c0, 4)
                    x0 = gl.amd.gfx1250.buffer_load(rptr, o0 + vo, mask=(o0 + gv < ke)[:, None], other=float("nan"))
                    i0 = o0 + vo
                    p = (i0 >= ks) & (i0 < ke) & (x0 == tt)
                    slot_t, wt_t = _chain(p.to(gl.int32), 4)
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


def run_v3(lg, ks, ke, out, vals=None, k=2048, vpt=16, warp_junk=True, wpe=8, nw=8):
    rows, width = lg.shape
    vptr = out if vals is None else vals
    vstride = out.stride(0) if vals is None else vals.stride(0)
    has_vals = vals is not None
    vec = 4 if lg.stride(0) % 4 == 0 else 1
    if width <= 4096:
        return _topk_prefill_reg_v3[(rows,)](
            lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
            K=k, N=4096, VEC=vec, HAS_VALS=has_vals, num_warps=8, waves_per_eu=wpe,
        )
    if width <= 8192:
        return _topk_prefill_reg_v3[(rows,)](
            lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
            K=k, N=8192, VEC=vec, HAS_VALS=has_vals, num_warps=16, waves_per_eu=wpe,
        )
    capw = 504 if width <= 32768 else 1016
    return _topk_prefill_stream_v3[(rows,)](
        lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
        K=k, VPT=vpt, CAPW=capw, RMIN=48, RANK_SIGMAS=5.5,
        VEC=vec, WARP_JUNK=warp_junk, HAS_VALS=has_vals, num_warps=nw, waves_per_eu=wpe,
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
        b32 = len(re.findall(r"\bbuffer_load_b32\b", asm))
        nb = len(re.findall(r"\bs_barrier_wait\b", asm))
        print(
            f"  ISA {name:18s}: VGPR={get(r'\.vgpr_count:\s+(\d+)'):>3s} "
            f"(spill={get(r'\.vgpr_spill_count:\s+(\d+)')}) "
            f"SGPR={get(r'\.sgpr_count:\s+(\d+)'):>3s} "
            f"(spill={get(r'\.sgpr_spill_count:\s+(\d+)')}) "
            f"LDS={comp.metadata.shared:>6d}B b128={b128:>2d} b32={b32:>2d} bar={nb:>2d}",
            flush=True,
        )

    for N_test, nm in ((4096, "reg4k"), (8192, "reg8k"), (32768, "str16_c504"), (93500, "str16_c1016")):
        lg = torch.randn((32, ((N_test + 255) // 256) * 256), device=dev)[:, :N_test]
        ks = torch.zeros(32, dtype=torch.int32, device=dev)
        ke = torch.full((32,), N_test, dtype=torch.int32, device=dev)
        out = torch.empty((32, 2048), dtype=torch.int32, device=dev)
        c = run_v3(lg, ks, ke, out, vpt=16, warp_junk=True, wpe=8)
        torch.cuda.synchronize()
        assert check_prefill_exact(lg, ks, ke, out) == "OK"
        isa_info(nm, c)

    flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
    print("\n=== V3 PREFILL COLD-L2 (VPT=16, WARP_JUNK=True, wpe=8) ===")
    print(f"{'tag':22s} {'M':>5s} {'ctx':>7s} {'med_us':>8s} {'min_us':>8s} {'roof_us':>8s} {'TB/s':>6s} {'%roof':>6s} {'chk'}")
    for M, ctx, layout, tag in PREFILL_SHAPES:
        g = torch.Generator(device=dev).manual_seed(42)
        cols = ((ctx + 255) // 256) * 256
        lg = torch.randn((M, cols), device=dev, generator=g)[:, :ctx]
        ks = torch.zeros(M, dtype=torch.int32, device=dev)
        ke = torch.arange(ctx - M + 1, ctx + 1, dtype=torch.int32, device=dev).clamp(min=1) if layout == "causal" else torch.full((M,), ctx, dtype=torch.int32, device=dev)
        out = torch.empty((M, 2048), dtype=torch.int32, device=dev)
        fn = lambda: run_v3(lg, ks, ke, out, vpt=16, warp_junk=True, wpe=8)
        fn()
        torch.cuda.synchronize()
        chk = check_prefill_exact(lg, ks, ke, out)
        med, mn = time_op(fn, flush, warmup=3, iters=12)
        byt = 4.0 * float((ke - ks).sum().item()) + 4.0 * M * 2048
        roof = max(LAUNCH_FLOOR_US, byt / HBM_BW * 1e6)
        print(f"{tag:22s} {M:5d} {ctx:7d} {med:8.2f} {mn:8.2f} {roof:8.2f} {byt/(med*1e-6)/1e12:6.2f} {100*roof/med:5.1f}% {chk}", flush=True)
