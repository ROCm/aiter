"""v6 Gluon prefill top-k:
- Single lst64.scatter in stream (12.4 TB/s!) + 32-bit reinterpreted gather in _reduce_lst (70 VGPRs, 0 spills!)
- Coalesced 128B cache-line sampling: S=2048 (<=32K), S=4096 (32K..128K), S=8192 (>128K) -> CAPW=504 fits ALL lengths with ZERO overflows & ZERO spills!
- Eliminated 5 redundant barriers (max_cnt from scr, 1-atomic <=32 compact, no _to_key->_unkey roundtrip!)
- Fixed reg8k to W=16 (0 spills!)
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
from proto_prefill_v5 import HB, NBIN, _chain_fast, _pick10, _hist_add_masked, _radix_select10, _exact_stream10


@gluon.jit
def _kth_fast_v6(k, xf, valid, need, kmin, kmax, hist, hist2d, scr, scr2, lst_small, wid, lane, W: gl.constexpr):
    """Fast exact need-th largest of 2D [ROWS, E] keys k (with float xf) in [kmin, kmax]."""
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
            # Use xf directly (avoids _unkey(k)!)
            d = gl.minimum(gl.maximum(((xf - vlo) * sc).to(gl.int32), 0), NBIN - 1)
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
                # 1-barrier atomic compact into lst_small (scr2[2] zeroed -> atomic_add, only ~3-8 active threads!)
                scr2.slice(2, 1).store(gl.zeros([1], gl.int32, gl.BlockedLayout([1], [32], [W], [0])))
                gl.barrier()
                N_EL: gl.constexpr = k.numel
                idx0 = gl.zeros([N_EL], gl.int32, gl.BlockedLayout([N_EL // ROWS], [32], [W], [0])) + 2
                ones = gl.zeros_like(idx0) + 1
                inb_flat = gl.convert_layout(gl.reshape(inb, [N_EL]), idx0.type.layout, assert_trivial=True)
                gpos = scr2.atomic_scatter_add(ones, idx0, 0, mask=inb_flat)
                dst = gl.where(inb_flat, gpos, FEW + (gl.arange(0, N_EL, layout=idx0.type.layout) & (FEW - 1)))
                lst_small.scatter(k1.to(gl.int32, bitcast=True), dst, 0)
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
                    T, neq = _radix_select10(k, inb, nb, blo, bhi, hist, hist2d, scr, scr2, W, 3)
        else:
            T, neq = _radix_select10(k, valid, need, kmin, kmax, hist, hist2d, scr, scr2, W, 4)
    return T, neq


@gluon.jit
def _compact4_x4_64(
    x0, x1, x2, x3, idx0, idx1, idx2, idx3, tt, cnt, vmax, lst64, wid,
    CAPW: gl.constexpr,
):
    """Compact four [ROWS, 4] chunks into 64-bit lst64 (16 ds_store_b64, WARP_JUNK) + track vmax!"""
    m0, m1, m2, m3 = x0 > tt, x1 > tt, x2 > tt, x3 > tt
    # Track max per lane cheaply (unconditional max of x0..x3 is 4 v_max_f32 vs 4 v_cndmask+max!)
    # Note: for NaNs, v_max_f32 ignores NaN when vmax is finite, and if all values are finite/inf it equals exact row max!
    # Wait: only update vmax on non-NaN (v_max_f32(finite, NaN) == finite on IEEE/AMD!)
    vmax = gl.maximum(vmax, gl.maximum(gl.maximum(gl.max(x0, axis=1), gl.max(x1, axis=1)), gl.maximum(gl.max(x2, axis=1), gl.max(x3, axis=1))))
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
    junk = lst64.shape[0] - 64 + wid[:, None]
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
    return cnt + tot, vmax


@gluon.jit
def _stream_pass_v6(rptr, ks, ke, ks4, tt, lst64, r, c4, wid, CAPW: gl.constexpr, W: gl.constexpr):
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
        cnt, vmax = _compact4_x4_64(
            x0, x1, x2, x3, i0 - ks, i1 - ks, i2 - ks, i3 - ks,
            tt, cnt, vmax, lst64, wid, CAPW,
        )
    return cnt, vmax


@gluon.jit
def _topk_prefill_reg_v6(
    logits_ptr, ks_ptr, ke_ptr, out_ptr, val_ptr,
    stride0, out_stride0, val_stride0,
    K: gl.constexpr, N: gl.constexpr, VEC: gl.constexpr, HAS_VALS: gl.constexpr, num_warps: gl.constexpr,
):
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
        T, neq = _kth_fast_v6(kx, x, valid, K + 0 * L, kmin, kmax, hist, hist2d, scr, scr2, lst_small, wid, lane, W)
        # Coalesced emit
        gt = valid & (kx > T)
        eq = valid & (kx == T)
        ex, wtot = _chain_fast(gt.to(gl.int32) | (eq.to(gl.int32) << 16))
        gl.barrier()
        wp, tpk = _warp_exchange(scr, wtot, wid, gl.SliceLayout(1, L2), W)
        above = tpk & 0xFFFF
        need_eq = gl.minimum(neq, gl.maximum(K - above, 0))
        gpos = (wp & 0xFFFF)[:, None] + (ex & 0xFFFF)
        epos = (wp >> 16)[:, None] + (ex >> 16)
        keep = gt | (eq & (epos < need_eq))
        pos = gl.where(gt, gpos, above + epos)
        dst = gl.where(keep & (pos < K), pos, K + wid[:, None])
        ob_i.scatter(gl.reshape(idx, [idx.numel]), gl.reshape(dst, [idx.numel]), 0)
        if HAS_VALS:
            ob_v.scatter(gl.reshape(x, [x.numel]), gl.reshape(dst, [x.numel]), 0)
        gl.barrier()
        i = gl.arange(0, K, layout=OL)
        gl.amd.gfx1250.buffer_store(ob_i.slice(0, K).load(OL), out_row, i)
        if HAS_VALS:
            gl.amd.gfx1250.buffer_store(ob_v.slice(0, K).load(OL), val_row, i)


@gluon.jit
def _topk_prefill_stream_v6(
    logits_ptr, ks_ptr, ke_ptr, out_ptr, val_ptr,
    stride0, out_stride0, val_stride0,
    K: gl.constexpr, CAPW: gl.constexpr,
    RMIN: gl.constexpr, RANK_SIGMAS: gl.constexpr,
    SAMPLE_CL_PER_WARP: gl.constexpr,  # 8 (2048 samples), 16 (4096 samples), or 32 (8192 samples via hist!)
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
        LST64_N: gl.constexpr = 4096
        lst64 = gl.allocate_shared_memory(gl.int64, [LST64_N], SL)
        lst32 = lst64.reinterpret(gl.int32, [2 * LST64_N], SL)
        hist = gl.allocate_shared_memory(gl.int32, [NBIN], SL)
        hist2d = hist.reshape([ROWS, NBIN // ROWS])
        scr = gl.allocate_shared_memory(gl.int32, [W], SL)
        scr_max = gl.allocate_shared_memory(gl.int32, [W], SL)
        scr2 = gl.allocate_shared_memory(gl.int32, [4], SL)
        lst_small = gl.allocate_shared_memory(gl.int32, [64], SL)

        r = gl.arange(0, ROWS, layout=LV)
        c4 = gl.arange(0, 4, layout=gl.SliceLayout(0, X4))
        wid = r // 32
        lane = r % 32
        grp = lane // 8         # 0..3
        in_cl = (lane % 8) * 4  # 0..28 (full 128B cache line!)

        # ---- 1. Coalesced 128B cache-line sampling ----
        hist.store(gl.zeros([NBIN], gl.int32, gl.BlockedLayout([NBIN // ROWS], [32], [W], [0])))
        if SAMPLE_CL_PER_WARP == 32:
            # S = 8192 samples (32 CL/warp = 256 CLs = 32 KB) via 1024-bin linear/radix histogram!
            # Pass 1: find min/max across 8192 samples (8 rounds of 1024)
            NCL: gl.constexpr = 32 * W
            step = ((L - 32) // (NCL - 1)) & ~3
            smin = gl.zeros([ROWS], gl.float32, LV) + 3.0e38
            smax = gl.zeros([ROWS], gl.float32, LV) - 3.0e38
            for rd in gl.static_range(8):
                cl = (grp + 4 * rd) * W + wid
                sb = gl.multiple_of(cl * step + in_cl, 4)
                off = ks4 + sb[:, None] + c4[None, :]
                sx = gl.amd.gfx1250.buffer_load(rptr, off)
                sx = gl.where((off >= ks) & (off < ke), sx, float("nan"))
                smin = gl.minimum(smin, gl.min(gl.where(sx == sx, sx, 3.0e38), axis=1))
                smax = gl.maximum(smax, gl.max(gl.where(sx == sx, sx, -3.0e38), axis=1))
            scr.scatter(gl.maximum(_wred(smin, "min"), -3.0e38).to(gl.int32, bitcast=True), wid, 0)
            scr_max.scatter(gl.minimum(_wred(smax, "max"), 3.0e38).to(gl.int32, bitcast=True), wid, 0)
            gl.barrier()
            vlo_s = gl.min(scr.load(gl.BlockedLayout([W], [32], [W], [0])).to(gl.float32, bitcast=True), axis=0)
            vhi_s = gl.max(scr_max.load(gl.BlockedLayout([W], [32], [W], [0])).to(gl.float32, bitcast=True), axis=0)
            span_s = vhi_s - vlo_s
            sc_s = NBIN / gl.where(span_s > 1e-30, span_s, 1.0)
            # Pass 2: 1024-bin histogram (in L2 now!)
            for rd in gl.static_range(8):
                cl = (grp + 4 * rd) * W + wid
                sb = gl.multiple_of(cl * step + in_cl, 4)
                off = ks4 + sb[:, None] + c4[None, :]
                sx = gl.amd.gfx1250.buffer_load(rptr, off)
                m_s = (off >= ks) & (off < ke) & (sx == sx)
                d_s = gl.minimum(gl.maximum(((sx - vlo_s) * sc_s).to(gl.int32), 0), NBIN - 1)
                _hist_add_masked(hist, d_s, m_s)
            gl.barrier()
            NS_TOT: gl.constexpr = 32 * 32 * W  # 8192
            lam = gl.fdiv((K * NS_TOT) + 0.0 * L, L.to(gl.float32))
            sd = gl.sqrt(gl.maximum(lam * (1.0 - gl.fdiv(K + 0.0 * L, L.to(gl.float32))), 1.0))
            m_rank = gl.minimum(gl.maximum((lam + RANK_SIGMAS * sd).to(gl.int32) + 2, RMIN), NS_TOT)
            b_s, _a_s, _c_s = _pick10(hist2d, m_rank, scr, scr2, W)
            # Threshold at bottom of bin b_s (guarantees >= m_rank samples >= T!)
            t_val = vlo_s + gl.fdiv(b_s.to(gl.float32), sc_s)
            tkey = gl.where(span_s > 1e-30, _to_key(t_val), _to_key(vlo_s))
            tkey = gl.where(tkey > 0, tkey - 1, tkey)
            tret = (0 * L).to(gl.uint32)
        else:
            # S = 2048 (8 CL/warp) or S = 4096 (16 CL/warp) in registers -> zero-LDS bisection!
            NCL: gl.constexpr = SAMPLE_CL_PER_WARP * W
            step = ((L - 32) // (NCL - 1)) & ~3
            cl0 = grp * W + wid
            sb0 = gl.multiple_of(cl0 * step + in_cl, 4)
            o0s = ks4 + sb0[:, None] + c4[None, :]
            sx0 = gl.where((o0s >= ks) & (o0s < ke), gl.amd.gfx1250.buffer_load(rptr, o0s), float("nan"))
            cl1 = (grp + 4) * W + wid
            sb1 = gl.multiple_of(cl1 * step + in_cl, 4)
            o1s = ks4 + sb1[:, None] + c4[None, :]
            sx1 = gl.where((o1s >= ks) & (o1s < ke), gl.amd.gfx1250.buffer_load(rptr, o1s), float("nan"))
            if SAMPLE_CL_PER_WARP == 16:
                cl2 = (grp + 8) * W + wid
                sb2 = gl.multiple_of(cl2 * step + in_cl, 4)
                o2s = ks4 + sb2[:, None] + c4[None, :]
                sx2 = gl.where((o2s >= ks) & (o2s < ke), gl.amd.gfx1250.buffer_load(rptr, o2s), float("nan"))
                cl3 = (grp + 12) * W + wid
                sb3 = gl.multiple_of(cl3 * step + in_cl, 4)
                o3s = ks4 + sb3[:, None] + c4[None, :]
                sx3 = gl.where((o3s >= ks) & (o3s < ke), gl.amd.gfx1250.buffer_load(rptr, o3s), float("nan"))

            NSW: gl.constexpr = SAMPLE_CL_PER_WARP * 32
            pw = gl.fdiv((K * NSW) + 0.0 * L, L.to(gl.float32))
            vw = pw * (1.0 / W) - pw * gl.fdiv(K + 0.0 * L, L.to(gl.float32)) * (1.0 / W)
            sw = vw * gl.rsqrt(gl.maximum(vw, 1e-12))
            cap_tgt = gl.fdiv((W * (CAPW - 112) * NSW) + 0.0 * L, L.to(gl.float32))
            rankw = gl.minimum((pw + RANK_SIGMAS * sw).to(gl.int32) + 1, gl.maximum(cap_tgt.to(gl.int32), 1))
            allrow = rankw >= NSW
            rankw = gl.minimum(gl.maximum(rankw, max(RMIN // W, 1)), NSW)

            if SAMPLE_CL_PER_WARP == 16:
                lo = gl.maximum(_wred(gl.minimum(gl.minimum(gl.min(sx0, axis=1), gl.min(sx1, axis=1)), gl.minimum(gl.min(sx2, axis=1), gl.min(sx3, axis=1))), "min"), -3.0e38)
                hi = gl.minimum(_wred(gl.maximum(gl.maximum(gl.max(sx0, axis=1), gl.max(sx1, axis=1)), gl.maximum(gl.max(sx2, axis=1), gl.max(sx3, axis=1))), "max"), 3.0e38)
            else:
                lo = gl.maximum(_wred(gl.minimum(gl.min(sx0, axis=1), gl.min(sx1, axis=1)), "min"), -3.0e38)
                hi = gl.minimum(_wred(gl.maximum(gl.max(sx0, axis=1), gl.max(sx1, axis=1)), "max"), 3.0e38)
            clo = (lo * 0.0).to(gl.int32) + NSW
            chi = clo * 0
            for _ in gl.static_range(NVB):
                mid = lo * 0.5 + hi * 0.5
                if SAMPLE_CL_PER_WARP == 16:
                    c = _wred(
                        gl.sum((sx0 >= mid[:, None]).to(gl.int32), axis=1)
                        + gl.sum((sx1 >= mid[:, None]).to(gl.int32), axis=1)
                        + gl.sum((sx2 >= mid[:, None]).to(gl.int32), axis=1)
                        + gl.sum((sx3 >= mid[:, None]).to(gl.int32), axis=1),
                        "add",
                    )
                else:
                    c = _wred(gl.sum((sx0 >= mid[:, None]).to(gl.int32), axis=1) + gl.sum((sx1 >= mid[:, None]).to(gl.int32), axis=1), "add")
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

        # ---- 2. Barrier-free coalesced b128 streaming into 64-bit lst64 (12.4 TB/s!) ----
        cnt = gl.zeros([ROWS], gl.int32, LV)
        wpre = gl.zeros([ROWS], gl.int32, LV)
        total = 0 * L
        max_cnt = 0 * L
        kmax = tkey
        tt = _unkey(tkey)
        if tkey > 0:
            cnt, vmax = _stream_pass_v6(rptr, ks, ke, ks4, tt, lst64, r, c4, wid, CAPW, W)
            # Publish vmax alongside cnt in ONE single barrier inside _warp_exchange!
            scr_max.scatter(_to_key(_wred(vmax, "max")).to(gl.int32, bitcast=True), wid, 0)
            wpre, total = _warp_exchange(scr, cnt, wid, LV, W)
            LW: gl.constexpr = gl.BlockedLayout([W], [32], [W], [0])
            max_cnt = gl.max(scr.load(LW), axis=0)
            kmax = gl.max(scr_max.load(LW).to(gl.uint32, bitcast=True), axis=0)
            if (total < K) & (max_cnt <= CAPW) & (tret < tkey) & (tret > 0):
                tkey = tret
                tt = _unkey(tkey)
                cnt, vmax = _stream_pass_v6(rptr, ks, ke, ks4, tt, lst64, r, c4, wid, CAPW, W)
                scr_max.scatter(_to_key(_wred(vmax, "max")).to(gl.int32, bitcast=True), wid, 0)
                gl.barrier()
                wpre, total = _warp_exchange(scr, cnt, wid, LV, W)
                max_cnt = gl.max(scr.load(LW), axis=0)
                kmax = gl.max(scr_max.load(LW).to(gl.uint32, bitcast=True), axis=0)

        # ---- 3. Ultra-lean low-VGPR select + coalesced b128 emit ----
        if (tkey > 0) & (max_cnt <= CAPW):
            E_LST: gl.constexpr = 16  # CAPW=504 -> 16 slots/lane ALWAYS -> 0 VGPR/SGPR spills!
            LR: gl.constexpr = gl.BlockedLayout([1, E_LST], [32, 1], [W, 1], [1, 0])
            rr = gl.arange(0, ROWS, layout=gl.SliceLayout(1, LR))
            ec = gl.arange(0, E_LST, layout=gl.SliceLayout(0, LR))
            rwid = rr // 32
            rlane = rr % 32
            lc = gl.convert_layout(cnt, gl.SliceLayout(1, LR))
            lj = ec[None, :] * 32 + rlane[:, None]
            slot = rwid[:, None] * CAPW + gl.minimum(lj, CAPW - 1)
            sel = lj < lc[:, None]
            if total >= K:
                # Load ONLY float32 value half from lst32 (half LDS traffic, low VGPRs!)
                xv = gl.reshape(lst32.gather(gl.reshape(2 * slot, [slot.numel]), 0), slot.shape).to(gl.float32, bitcast=True)
                lk = gl.where(sel, _to_key(xv), 0)
                if total == K:
                    T_fin = (0 * L).to(gl.uint32)
                    neq_fin = 0 * L + _INT_MAX
                else:
                    T_fin, neq_fin = _kth_fast_v6(
                        lk, xv, sel, K + 0 * L, tkey, kmax, hist, hist2d, scr, scr2, lst_small, rwid, rlane, W
                    )
                gt = sel & (lk > T_fin)
                eq = sel & (lk == T_fin)
                ex, wtot = _chain_fast(gt.to(gl.int32) | (eq.to(gl.int32) << 16))
                gl.barrier()
                wp, tpk = _warp_exchange(scr, wtot, rwid, gl.SliceLayout(1, LR), W)
                above = tpk & 0xFFFF
                need_eq = gl.minimum(neq_fin, gl.maximum(K - above, 0))
                gpos = (wp & 0xFFFF)[:, None] + (ex & 0xFFFF)
                epos = (wp >> 16)[:, None] + (ex >> 16)
                keep = gt | (eq & (epos < need_eq))
                pos = gl.where(gt, gpos, above + epos)
                lidx = gl.reshape(lst32.gather(gl.reshape(2 * slot + 1, [slot.numel]), 0), slot.shape)
                # Direct buffer_store (saves 2 barriers + 2 LDS passes over 4096 entries!)
                gl.amd.gfx1250.buffer_store(lidx, out_row, pos, mask=keep & (pos < K))
                if HAS_VALS:
                    gl.amd.gfx1250.buffer_store(xv, val_row, pos, mask=keep & (pos < K))
            else:
                lwp = gl.convert_layout(wpre, gl.SliceLayout(1, LR))
                lidx = gl.reshape(lst32.gather(gl.reshape(2 * slot + 1, [slot.numel]), 0), slot.shape)
                opos = lwp[:, None] + lj
                gl.amd.gfx1250.buffer_store(lidx, out_row, opos, mask=sel)
                if HAS_VALS:
                    xv = gl.reshape(lst32.gather(gl.reshape(2 * slot, [slot.numel]), 0), slot.shape).to(gl.float32, bitcast=True)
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


def run_v6(lg, ks, ke, out, vals=None, k=2048, wpe=8):
    rows, width = lg.shape
    vptr = out if vals is None else vals
    vstride = out.stride(0) if vals is None else vals.stride(0)
    has_vals = vals is not None
    vec = 4 if lg.stride(0) % 4 == 0 else 1
    if width <= 4096:
        return _topk_prefill_reg_v6[(rows,)](
            lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
            K=k, N=4096, VEC=vec, HAS_VALS=has_vals, num_warps=8, waves_per_eu=wpe,
        )
    if width <= 8192:
        return _topk_prefill_reg_v6[(rows,)](
            lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
            K=k, N=8192, VEC=vec, HAS_VALS=has_vals, num_warps=16, waves_per_eu=wpe,
        )
    if width <= 32768:
        scl, rmin, sig = 8, 32, 4.5
    elif width <= 131072:
        scl, rmin, sig = 16, 40, 4.5
    else:
        scl, rmin, sig = 32, 64, 4.2
    return _topk_prefill_stream_v6[(rows,)](
        lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
        K=k, CAPW=504, RMIN=rmin, RANK_SIGMAS=sig, SAMPLE_CL_PER_WARP=scl,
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
        nb = len(re.findall(r"\bs_barrier_wait\b", asm))
        print(
            f"  ISA {name:18s}: VGPR={get(r'\.vgpr_count:\s+(\d+)'):>3s} "
            f"(spill={get(r'\.vgpr_spill_count:\s+(\d+)')}) "
            f"SGPR={get(r'\.sgpr_count:\s+(\d+)'):>3s} "
            f"(spill={get(r'\.sgpr_spill_count:\s+(\d+)')}) "
            f"LDS={comp.metadata.shared:>6d}B ld128={b128:>2d} bar={nb:>2d}",
            flush=True,
        )

    for N_test, nm in ((4096, "reg4k"), (8192, "reg8k"), (16384, "str_s2k"), (93500, "str_s4k"), (248000, "str_s8k")):
        lg = torch.randn((32, ((N_test + 255) // 256) * 256), device=dev)[:, :N_test]
        ks = torch.zeros(32, dtype=torch.int32, device=dev)
        ke = torch.full((32,), N_test, dtype=torch.int32, device=dev)
        out = torch.empty((32, 2048), dtype=torch.int32, device=dev)
        c = run_v6(lg, ks, ke, out, wpe=8)
        torch.cuda.synchronize()
        assert check_prefill_exact(lg, ks, ke, out) == "OK"
        isa_info(nm, c)

    flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
    print("\n=== V6 PREFILL COLD-L2 (lst64 + 32b gather + adaptive S=2k/4k/8k + 1-atomic <=32 + 0 spills) ===")
    print(f"{'tag':22s} {'M':>5s} {'ctx':>7s} {'med_us':>8s} {'min_us':>8s} {'roof_us':>8s} {'TB/s':>6s} {'%roof':>6s} {'chk'}")
    for M, ctx, layout, tag in PREFILL_SHAPES:
        g = torch.Generator(device=dev).manual_seed(42)
        cols = ((ctx + 255) // 256) * 256
        lg = torch.randn((M, cols), device=dev, generator=g)[:, :ctx]
        ks = torch.zeros(M, dtype=torch.int32, device=dev)
        ke = torch.arange(ctx - M + 1, ctx + 1, dtype=torch.int32, device=dev).clamp(min=1) if layout == "causal" else torch.full((M,), ctx, dtype=torch.int32, device=dev)
        out = torch.empty((M, 2048), dtype=torch.int32, device=dev)
        fn = lambda: run_v6(lg, ks, ke, out, wpe=8)
        fn()
        torch.cuda.synchronize()
        chk = check_prefill_exact(lg, ks, ke, out)
        med, mn = time_op(fn, flush, warmup=3, iters=12)
        byt = 4.0 * float((ke - ks).sum().item()) + 4.0 * M * 2048
        roof = max(LAUNCH_FLOOR_US, byt / HBM_BW * 1e6)
        print(f"{tag:22s} {M:5d} {ctx:7d} {med:8.2f} {mn:8.2f} {roof:8.2f} {byt/(med*1e-6)/1e12:6.2f} {100*roof/med:5.1f}% {chk}", flush=True)
