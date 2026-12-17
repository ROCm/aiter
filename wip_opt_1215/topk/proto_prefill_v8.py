"""v8 Gluon prefill top-k ablation & optimization:
- NBIN=256 (BPT=1 -> 1 KB LDS, zero BPT loop in _pick256!)
- Zero gl.max(..., axis=0) in <=32 rank (direct scr2.scatter!)
- CAPW=1016 for width > 16384 (fixes 32K!) with 2-half E_LST=16 reduce (0 VGPR/SGPR spills!)
- Test W=8 vs W=4, direct emit vs ob coalesced b128 emit, and cache hint!
"""
import re
import sys
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.standard import _sum_combine

sys.path.insert(0, "/workspace/moe_work/opt_1215/topk")
from proto_prefill import _INT_MAX, _to_key, _unkey, _minmax_combine, _wred, _wscan_ex, _warp_exchange
from proto_prefill_v5 import _chain_fast, _hist_add_masked
from proto_prefill_v7 import _compact4_x4_lean, _stream_pass_v7, _load_lst_half, NVB5

HB8 = gl.constexpr(8)
NBIN8 = gl.constexpr(256)


@gluon.jit
def _pick_nb(hist, need, scr, scr2, NB: gl.constexpr, W: gl.constexpr):
    """Ultra-lean pick when NB == 32 * W (BPT=1 -> ZERO inner loop!). Zeroes hist."""
    ROWS: gl.constexpr = 32 * W
    BPT: gl.constexpr = NB // ROWS
    HL: gl.constexpr = gl.BlockedLayout([BPT], [32], [W], [0])
    h = hist.load(HL)
    if BPT == 1:
        t = gl.arange(0, NB, layout=HL)
        ex, wtot = _wscan_ex(h)
        sinc = wtot - ex
        wpre, call = _warp_exchange(scr, wtot, t // 32, HL, W)
        hist.store(gl.zeros([NB], gl.int32, HL))
        incl = call - wpre - wtot + sinc
        after = incl - h
        hit = (after < need) & (incl >= need)
        scr2.scatter(t | (after << 12), gl.where(hit, 0, 2), 0)
        scr2.scatter(h, gl.where(hit, 1, 3), 0)
        gl.barrier()
        LW1: gl.constexpr = gl.BlockedLayout([1], [32], [W], [0])
        v = gl.max(scr2.slice(0, 1).load(LW1), axis=0)
        return v & 4095, v >> 12, gl.max(scr2.slice(1, 1).load(LW1), axis=0)
    else:
        H2: gl.constexpr = gl.BlockedLayout([1, BPT], [32, 1], [W, 1], [1, 0])
        LV: gl.constexpr = gl.SliceLayout(1, H2)
        h2 = gl.convert_layout(gl.reshape(h, [ROWS, BPT]), H2, assert_trivial=True)
        t = gl.arange(0, ROWS, layout=LV)
        c = gl.arange(0, BPT, layout=gl.SliceLayout(0, H2))
        tot = gl.sum(h2, axis=1)
        ex, wtot = _wscan_ex(tot)
        sinc = wtot - ex
        wpre, call = _warp_exchange(scr, wtot, t // 32, LV, W)
        hist.store(gl.zeros([NB], gl.int32, HL))
        after = call - wpre - wtot + sinc - tot
        incl = gl.zeros_like(h2)
        run = after
        for kk in gl.static_range(BPT):
            run = run + gl.sum(gl.where(c[None, :] == BPT - 1 - kk, h2, 0), axis=1)
            incl = gl.where(c[None, :] == BPT - 1 - kk, run[:, None], incl)
        hit = (incl - h2 < need) & (incl >= need)
        hb = gl.max(gl.where(hit, t[:, None] * BPT + c[None, :], -1), axis=1)
        scr2.scatter(hb | (gl.sum(gl.where(hit, incl - h2, 0), axis=1) << 12), gl.where(hb >= 0, 0, 2), 0)
        scr2.scatter(gl.sum(gl.where(hit, h2, 0), axis=1), gl.where(hb >= 0, 1, 3), 0)
        gl.barrier()
        LW1: gl.constexpr = gl.BlockedLayout([1], [32], [W], [0])
        v = gl.max(scr2.slice(0, 1).load(LW1), axis=0)
        return v & 4095, v >> 12, gl.max(scr2.slice(1, 1).load(LW1), axis=0)


@gluon.jit
def _rank_few_v8(lst_small, cnt, nb, scr2, FEW: gl.constexpr, W: gl.constexpr):
    """Rank cnt <= FEW keys in lst_small[0:FEW] -> (T, neq) via scr2 broadcast (0 gl.max CTA reduction!)."""
    ROWS: gl.constexpr = 32 * W
    SPT: gl.constexpr = FEW * FEW // ROWS
    LR: gl.constexpr = gl.BlockedLayout([1, SPT], [32 // (FEW // SPT), FEW // SPT], [W, 1], [1, 0])
    i = gl.arange(0, FEW, layout=gl.SliceLayout(1, LR))
    jx = gl.arange(0, FEW, layout=gl.SliceLayout(0, LR))
    ki = lst_small.slice(0, FEW).load(gl.SliceLayout(1, LR)).to(gl.uint32, bitcast=True)
    kj = lst_small.slice(0, FEW).load(gl.SliceLayout(0, LR)).to(gl.uint32, bitcast=True)
    live = (jx < cnt)[None, :]
    c2 = (live & (kj[None, :] > ki[:, None])).to(gl.int32) | ((live & (kj[None, :] == ki[:, None])).to(gl.int32) << 16)
    cs = gl.sum(c2, axis=1)
    ngt = cs & 0xFFFF
    nqe = cs >> 16
    hit = (i < cnt) & (ngt < nb) & (ngt + nqe >= nb)
    scr2.scatter(ki.to(gl.int32, bitcast=True), gl.where(hit, 0, 2), 0)
    scr2.scatter(nb - ngt, gl.where(hit, 1, 3), 0)
    gl.barrier()
    LW1: gl.constexpr = gl.BlockedLayout([1], [32], [W], [0])
    T = gl.max(scr2.slice(0, 1).load(LW1).to(gl.uint32, bitcast=True), axis=0)
    neq = gl.max(scr2.slice(1, 1).load(LW1), axis=0)
    return T, neq


@gluon.jit
def _radix_select_nb(k, valid, need, lo, hi, hist, scr, scr2, HBX: gl.constexpr, W: gl.constexpr, LEVELS: gl.constexpr = 4):
    NB: gl.constexpr = 1 << HBX
    neq = need * 0 + _INT_MAX
    done = need * 0
    for _lvl in gl.static_range(LEVELS):
        if done == 0:
            e = (((hi - lo) >> 1).to(gl.int32).to(gl.float32).to(gl.int32, bitcast=True) >> 23) - 125
            s = gl.maximum(e - HBX, 0)
            m = valid & (k >= lo) & (k <= hi)
            _hist_add_masked(hist, ((k - lo) >> s).to(gl.int32), m)
            gl.barrier()
            b, above, cnt = _pick_nb(hist, need, scr, scr2, NB, W)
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
def _kth_fast_nb(k, xf, valid, need, kmin, kmax, hist, scr, scr2, lst_small, HBX: gl.constexpr, W: gl.constexpr):
    """BPT=1 linear select + <=64 direct rank."""
    ROWS: gl.constexpr = 32 * W
    NB: gl.constexpr = 1 << HBX
    FEW: gl.constexpr = 64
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
            sc = NB / gl.where(ok, span, 1.0)
            d = gl.minimum(gl.maximum(((xf - vlo) * sc).to(gl.int32), 0), NB - 1)
            _hist_add_masked(hist, d, valid)
            gl.barrier()
            b, above, cnt = _pick_nb(hist, need, scr, scr2, NB, W)
            nb = need - above
            inb = valid & (d == b)
            if cnt == nb:
                inb1 = gl.convert_layout(gl.reshape(inb, [k.numel]), L1D, assert_trivial=True)
                T = gl.min(gl.where(inb1, k1, 0xFFFFFFFF), axis=0)
                neq = nb * 0 + _INT_MAX
            elif cnt <= FEW:
                scr2.slice(2, 1).store(gl.zeros([1], gl.int32, gl.BlockedLayout([1], [32], [W], [0])))
                gl.barrier()
                N_EL: gl.constexpr = k.numel
                idx0 = gl.zeros([N_EL], gl.int32, L1D) + 2
                ones = gl.zeros_like(idx0) + 1
                inb_f = gl.convert_layout(gl.reshape(inb, [N_EL]), L1D, assert_trivial=True)
                gp = scr2.atomic_scatter_add(ones, idx0, 0, mask=inb_f)
                dst = gl.where(inb_f, gp, FEW + (gl.arange(0, N_EL, layout=L1D) & (FEW - 1)))
                lst_small.scatter(k1.to(gl.int32, bitcast=True), dst, 0)
                gl.barrier()
                T, neq = _rank_few_v8(lst_small, cnt, nb, scr2, FEW, W)
            else:
                inb1 = gl.convert_layout(gl.reshape(inb, [k.numel]), L1D, assert_trivial=True)
                blo, bhi = gl.reduce((gl.where(inb1, k1, 0xFFFFFFFF), gl.where(inb1, k1, 0)), 0, _minmax_combine)
                if blo == bhi:
                    T = blo
                    neq = nb
                else:
                    T, neq = _radix_select_nb(k, inb, nb, blo, bhi, hist, scr, scr2, HBX, W, 4)
        else:
            T, neq = _radix_select_nb(k, valid, need, kmin, kmax, hist, scr, scr2, HBX, W, 4)
    return T, neq


@gluon.jit
def _exact_stream8(
    seg_ptr, L, hist, scr, scr2, out_row, val_row,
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
    for _lvl in gl.static_range(4):
        if done == 0:
            e = (((hi - lo) >> 1).to(gl.int32).to(gl.float32).to(gl.int32, bitcast=True) >> 23) - 125
            s = gl.maximum(e - HB8, 0)
            for base in range(0, L, CH):
                idx = base + pos
                valid = idx < L
                x = gl.amd.gfx1250.buffer_load(seg_ptr, idx, mask=valid, other=float("nan"))
                kx = _to_key(x)
                _hist_add_masked(hist, ((kx - lo) >> s).to(gl.int32), valid & (kx >= lo) & (kx <= hi))
            gl.barrier()
            b, above, cnt = _pick_nb(hist, need, scr, scr2, NBIN8, W)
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
        ex, wtot = _chain_fast(gt.to(gl.int32) | (eq.to(gl.int32) << 16))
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
def _topk_prefill_reg_v8(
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
        HB_R: gl.constexpr = 9 if W == 16 else 8
        NB_R: gl.constexpr = 1 << HB_R
        hist = gl.allocate_shared_memory(gl.int32, [NB_R], SL)
        hist.store(gl.zeros([NB_R], gl.int32, gl.BlockedLayout([NB_R // ROWS], [32], [W], [0])))
        scr = gl.allocate_shared_memory(gl.int32, [W], SL)
        scr2 = gl.allocate_shared_memory(gl.int32, [4], SL)
        lst_small = gl.allocate_shared_memory(gl.int32, [128], SL)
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
        gl.barrier()
        T, neq = _kth_fast_nb(kx, x, valid, K + 0 * L, kmin, kmax, hist, scr, scr2, lst_small, HB_R, W)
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
def _reduce_two_halves_v8(
    lst32, cnt, total, max_cnt, tkey, hist, scr, scr2, lst_small, out_row, val_row,
    K: gl.constexpr, CAPW: gl.constexpr, W: gl.constexpr, COAL_EMIT: gl.constexpr, HAS_VALS: gl.constexpr,
):
    ROWS: gl.constexpr = 32 * W
    E_LST: gl.constexpr = 16
    LR: gl.constexpr = gl.BlockedLayout([1, E_LST], [32, 1], [W, 1], [1, 0])
    LV: gl.constexpr = gl.SliceLayout(1, LR)
    L1D: gl.constexpr = gl.BlockedLayout([E_LST], [32], [W], [0])
    LW: gl.constexpr = gl.BlockedLayout([W], [32], [W], [0])
    OL: gl.constexpr = gl.BlockedLayout([max(K // ROWS, 1)], [32], [W], [0])
    rr = gl.arange(0, ROWS, layout=LV)
    ec = gl.arange(0, E_LST, layout=gl.SliceLayout(0, LR))
    rwid = rr // 32
    rlane = rr % 32
    lc = gl.convert_layout(cnt, LV)
    two_h = (CAPW > 512) & (max_cnt > 512)

    lk0, xv0, sel0, slot0 = _load_lst_half(lst32, lc, rwid, rlane, ec, 0, CAPW)

    if total == K:
        T_fin = (0 * total).to(gl.uint32)
        neq_fin = 0 * total + _INT_MAX
    elif two_h == 0:
        kmx = _wred(gl.max(lk0, axis=1), "max")
        scr.scatter(kmx.to(gl.int32, bitcast=True), rwid, 0)
        gl.barrier()
        kmax = gl.max(scr.load(LW).to(gl.uint32, bitcast=True), axis=0)
        gl.barrier()
        T_fin, neq_fin = _kth_fast_nb(
            lk0, xv0, sel0, K + 0 * total, tkey, kmax, hist, scr, scr2, lst_small, HB8, W
        )
    else:
        kmx = gl.max(lk0, axis=1)
        lk1, xv1, sel1, _s1 = _load_lst_half(lst32, lc, rwid, rlane, ec, 1, CAPW)
        kmx = gl.maximum(kmx, gl.max(lk1, axis=1))
        scr.scatter(_wred(kmx, "max").to(gl.int32, bitcast=True), rwid, 0)
        gl.barrier()
        kmax = gl.max(scr.load(LW).to(gl.uint32, bitcast=True), axis=0)
        gl.barrier()
        FEW: gl.constexpr = 64
        vlo = _unkey(tkey)
        vhi = _unkey(kmax)
        span = vhi - vlo
        ok = (kmax < 0xFF800000) & (tkey >= 0x00800000) & (span > 1e-30) & (span < 1e30)
        T_fin = tkey
        neq_fin = 0 * total + _INT_MAX
        if ok:
            sc = NBIN8 / gl.where(ok, span, 1.0)
            d0 = gl.minimum(gl.maximum(((xv0 - vlo) * sc).to(gl.int32), 0), NBIN8 - 1)
            _hist_add_masked(hist, d0, sel0)
            d1 = gl.minimum(gl.maximum(((xv1 - vlo) * sc).to(gl.int32), 0), NBIN8 - 1)
            _hist_add_masked(hist, d1, sel1)
            gl.barrier()
            b, above, cnt_b = _pick_nb(hist, K + 0 * total, scr, scr2, NBIN8, W)
            nb = K - above
            inb0 = sel0 & (d0 == b)
            inb1 = sel1 & (d1 == b)
            if cnt_b == nb:
                k0_1 = gl.convert_layout(gl.reshape(lk0, [lk0.numel]), L1D, assert_trivial=True)
                k1_1 = gl.convert_layout(gl.reshape(lk1, [lk1.numel]), L1D, assert_trivial=True)
                m0_1 = gl.convert_layout(gl.reshape(inb0, [inb0.numel]), L1D, assert_trivial=True)
                m1_1 = gl.convert_layout(gl.reshape(inb1, [inb1.numel]), L1D, assert_trivial=True)
                T_fin = gl.minimum(
                    gl.min(gl.where(m0_1, k0_1, 0xFFFFFFFF), axis=0),
                    gl.min(gl.where(m1_1, k1_1, 0xFFFFFFFF), axis=0),
                )
            elif cnt_b <= FEW:
                scr2.slice(2, 1).store(gl.zeros([1], gl.int32, gl.BlockedLayout([1], [32], [W], [0])))
                gl.barrier()
                N_EL: gl.constexpr = lk0.numel
                idx0 = gl.zeros([N_EL], gl.int32, L1D) + 2
                ones = gl.zeros_like(idx0) + 1
                ar = gl.arange(0, N_EL, layout=L1D)
                k0_f = gl.convert_layout(gl.reshape(lk0, [N_EL]), L1D, assert_trivial=True)
                m0_f = gl.convert_layout(gl.reshape(inb0, [N_EL]), L1D, assert_trivial=True)
                gp0 = scr2.atomic_scatter_add(ones, idx0, 0, mask=m0_f)
                lst_small.scatter(k0_f.to(gl.int32, bitcast=True), gl.where(m0_f, gp0, FEW + (ar & (FEW - 1))), 0)
                k1_f = gl.convert_layout(gl.reshape(lk1, [N_EL]), L1D, assert_trivial=True)
                m1_f = gl.convert_layout(gl.reshape(inb1, [N_EL]), L1D, assert_trivial=True)
                gp1 = scr2.atomic_scatter_add(ones, idx0, 0, mask=m1_f)
                lst_small.scatter(k1_f.to(gl.int32, bitcast=True), gl.where(m1_f, gp1, FEW + (ar & (FEW - 1))), 0)
                gl.barrier()
                T_fin, neq_fin = _rank_few_v8(lst_small, cnt_b, nb, scr2, FEW, W)
            else:
                lo = tkey
                hi = kmax
                need = nb
                done = 0 * total
                for _lvl in gl.static_range(4):
                    if done == 0:
                        e = (((hi - lo) >> 1).to(gl.int32).to(gl.float32).to(gl.int32, bitcast=True) >> 23) - 125
                        s = gl.maximum(e - HB8, 0)
                        _hist_add_masked(hist, ((lk0 - lo) >> s).to(gl.int32), inb0 & (lk0 >= lo) & (lk0 <= hi))
                        _hist_add_masked(hist, ((lk1 - lo) >> s).to(gl.int32), inb1 & (lk1 >= lo) & (lk1 <= hi))
                        gl.barrier()
                        bb, ab, cb = _pick_nb(hist, need, scr, scr2, NBIN8, W)
                        need = need - ab
                        lo = lo + (bb.to(gl.uint32) << s)
                        top = lo + ((1 << s) - 1).to(gl.uint32)
                        hi = gl.minimum(hi, gl.where(top < lo, ~(lo * 0), top))
                        if cb == need:
                            done = 0 * total + 1
                        elif (s == 0) | (lo == hi):
                            done = 0 * total + 1
                            neq_fin = need
                T_fin = lo
        else:
            lo = tkey
            hi = kmax
            need = K + 0 * total
            done = 0 * total
            for _lvl in gl.static_range(4):
                if done == 0:
                    e = (((hi - lo) >> 1).to(gl.int32).to(gl.float32).to(gl.int32, bitcast=True) >> 23) - 125
                    s = gl.maximum(e - HB8, 0)
                    _hist_add_masked(hist, ((lk0 - lo) >> s).to(gl.int32), sel0 & (lk0 >= lo) & (lk0 <= hi))
                    _hist_add_masked(hist, ((lk1 - lo) >> s).to(gl.int32), sel1 & (lk1 >= lo) & (lk1 <= hi))
                    gl.barrier()
                    bb, ab, cb = _pick_nb(hist, need, scr, scr2, NBIN8, W)
                    need = need - ab
                    lo = lo + (bb.to(gl.uint32) << s)
                    top = lo + ((1 << s) - 1).to(gl.uint32)
                    hi = gl.minimum(hi, gl.where(top < lo, ~(lo * 0), top))
                    if cb == need:
                        done = 0 * total + 1
                    elif (s == 0) | (lo == hi):
                        done = 0 * total + 1
                        neq_fin = need
            T_fin = lo

    # Emit
    gt0 = sel0 & (lk0 > T_fin)
    eq0 = sel0 & (lk0 == T_fin)
    ex0, wtot0 = _chain_fast(gt0.to(gl.int32) | (eq0.to(gl.int32) << 16))
    gl.barrier()
    wp0, tpk0 = _warp_exchange(scr, wtot0, rwid, LV, W)
    ab0 = tpk0 & 0xFFFF
    eq0_tot = tpk0 >> 16
    if two_h == 0:
        need_eq = gl.minimum(neq_fin, gl.maximum(K - ab0, 0))
        gpos0 = (wp0 & 0xFFFF)[:, None] + (ex0 & 0xFFFF)
        epos0 = (wp0 >> 16)[:, None] + (ex0 >> 16)
        keep0 = gt0 | (eq0 & (epos0 < need_eq))
        pos0 = gl.where(gt0, gpos0, ab0 + epos0)
        lidx0 = gl.reshape(lst32.gather(gl.reshape(2 * slot0 + 1, [slot0.numel]), 0), slot0.shape)
        if COAL_EMIT:
            gl.barrier()
            dst0 = gl.where(keep0 & (pos0 < K), pos0, K + rwid[:, None])
            lst32.scatter(gl.reshape(lidx0, [lidx0.numel]), gl.reshape(dst0, [lidx0.numel]), 0)
            if HAS_VALS:
                lst32.scatter(gl.reshape(xv0.to(gl.int32, bitcast=True), [xv0.numel]), gl.reshape(dst0 + 2 * K, [xv0.numel]), 0)
            gl.barrier()
            i = gl.arange(0, K, layout=OL)
            gl.amd.gfx1250.buffer_store(lst32.slice(0, K).load(OL), out_row, i)
            if HAS_VALS:
                gl.amd.gfx1250.buffer_store(lst32.slice(2 * K, K).load(OL).to(gl.float32, bitcast=True), val_row, i)
        else:
            gl.amd.gfx1250.buffer_store(lidx0, out_row, pos0, mask=keep0 & (pos0 < K))
            if HAS_VALS:
                gl.amd.gfx1250.buffer_store(xv0, val_row, pos0, mask=keep0 & (pos0 < K))
    else:
        lk1e, xv1e, sel1e, slot1 = _load_lst_half(lst32, lc, rwid, rlane, ec, 1, CAPW)
        gt1 = sel1e & (lk1e > T_fin)
        eq1 = sel1e & (lk1e == T_fin)
        ex1, wtot1 = _chain_fast(gt1.to(gl.int32) | (eq1.to(gl.int32) << 16))
        gl.barrier()
        wp1, tpk1 = _warp_exchange(scr, wtot1, rwid, LV, W)
        ab_all = ab0 + (tpk1 & 0xFFFF)
        need_eq = gl.minimum(neq_fin, gl.maximum(K - ab_all, 0))
        gpos0 = (wp0 & 0xFFFF)[:, None] + (ex0 & 0xFFFF)
        epos0 = (wp0 >> 16)[:, None] + (ex0 >> 16)
        keep0 = gt0 | (eq0 & (epos0 < need_eq))
        pos0 = gl.where(gt0, gpos0, ab_all + epos0)
        lidx0 = gl.reshape(lst32.gather(gl.reshape(2 * slot0 + 1, [slot0.numel]), 0), slot0.shape)
        gl.amd.gfx1250.buffer_store(lidx0, out_row, pos0, mask=keep0 & (pos0 < K))
        if HAS_VALS:
            gl.amd.gfx1250.buffer_store(xv0, val_row, pos0, mask=keep0 & (pos0 < K))
        gpos1 = ab0 + (wp1 & 0xFFFF)[:, None] + (ex1 & 0xFFFF)
        epos1 = eq0_tot + (wp1 >> 16)[:, None] + (ex1 >> 16)
        keep1 = gt1 | (eq1 & (epos1 < need_eq))
        pos1 = gl.where(gt1, gpos1, ab_all + epos1)
        lidx1 = gl.reshape(lst32.gather(gl.reshape(2 * slot1 + 1, [slot1.numel]), 0), slot1.shape)
        gl.amd.gfx1250.buffer_store(lidx1, out_row, pos1, mask=keep1 & (pos1 < K))
        if HAS_VALS:
            gl.amd.gfx1250.buffer_store(xv1e, val_row, pos1, mask=keep1 & (pos1 < K))


@gluon.jit
def _topk_prefill_stream_v8(
    logits_ptr, ks_ptr, ke_ptr, out_ptr, val_ptr,
    stride0, out_stride0, val_stride0,
    K: gl.constexpr, CAPW: gl.constexpr,
    RMIN: gl.constexpr, RANK_SIGMAS: gl.constexpr,
    SAMPLE_CL_PER_WARP: gl.constexpr,
    COAL_EMIT: gl.constexpr, VEC: gl.constexpr, HAS_VALS: gl.constexpr, num_warps: gl.constexpr,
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
        lst32 = lst64.reinterpret(gl.int32, [2 * LST64_N], SL)
        hist = gl.allocate_shared_memory(gl.int32, [NBIN8], SL)
        scr = gl.allocate_shared_memory(gl.int32, [W], SL)
        scr2 = gl.allocate_shared_memory(gl.int32, [4], SL)
        lst_small = gl.allocate_shared_memory(gl.int32, [128], SL)

        r = gl.arange(0, ROWS, layout=LV)
        c4 = gl.arange(0, 4, layout=gl.SliceLayout(0, X4))
        wid = r // 32
        lane = r % 32
        grp = lane // 8
        in_cl = (lane % 8) * 4

        NCL: gl.constexpr = SAMPLE_CL_PER_WARP * W
        step = ((L - 32) // (NCL - 1)) & ~3
        cl0 = grp * W + wid
        sb0 = gl.multiple_of(cl0 * step + in_cl, 4)
        o0s = ks4 + sb0[:, None] + c4[None, :]
        sx0 = gl.amd.gfx1250.buffer_load(rptr, o0s)
        if SAMPLE_CL_PER_WARP >= 8:
            cl1 = (grp + 4) * W + wid
            sb1 = gl.multiple_of(cl1 * step + in_cl, 4)
            o1s = ks4 + sb1[:, None] + c4[None, :]
            sx1 = gl.amd.gfx1250.buffer_load(rptr, o1s)
        if SAMPLE_CL_PER_WARP >= 16:
            cl2 = (grp + 8) * W + wid
            sb2 = gl.multiple_of(cl2 * step + in_cl, 4)
            o2s = ks4 + sb2[:, None] + c4[None, :]
            sx2 = gl.amd.gfx1250.buffer_load(rptr, o2s)
            cl3 = (grp + 12) * W + wid
            sb3 = gl.multiple_of(cl3 * step + in_cl, 4)
            o3s = ks4 + sb3[:, None] + c4[None, :]
            sx3 = gl.amd.gfx1250.buffer_load(rptr, o3s)
        hist.store(gl.zeros([NBIN8], gl.int32, gl.BlockedLayout([max(NBIN8 // ROWS, 1)], [32], [W], [0])))

        sx0 = gl.where((o0s >= ks) & (o0s < ke), sx0, float("nan"))
        if SAMPLE_CL_PER_WARP >= 8:
            sx1 = gl.where((o1s >= ks) & (o1s < ke), sx1, float("nan"))
        if SAMPLE_CL_PER_WARP >= 16:
            sx2 = gl.where((o2s >= ks) & (o2s < ke), sx2, float("nan"))
            sx3 = gl.where((o3s >= ks) & (o3s < ke), sx3, float("nan"))

        NSW: gl.constexpr = SAMPLE_CL_PER_WARP * 32
        pw = gl.fdiv((K * NSW) + 0.0 * L, L.to(gl.float32))
        vw = pw * (1.0 / W) - pw * gl.fdiv(K + 0.0 * L, L.to(gl.float32)) * (1.0 / W)
        sw = vw * gl.rsqrt(gl.maximum(vw, 1e-12))
        cap_tgt = gl.fdiv((W * (CAPW - 144) * NSW) + 0.0 * L, L.to(gl.float32))
        rankw = gl.minimum((pw + RANK_SIGMAS * sw).to(gl.int32) + 1, gl.maximum(cap_tgt.to(gl.int32), 1))
        allrow = rankw >= NSW
        rankw = gl.minimum(gl.maximum(rankw, max(RMIN // W, 1)), NSW)

        if SAMPLE_CL_PER_WARP == 16:
            lo = gl.maximum(_wred(gl.minimum(gl.minimum(gl.min(sx0, axis=1), gl.min(sx1, axis=1)), gl.minimum(gl.min(sx2, axis=1), gl.min(sx3, axis=1))), "min"), -3.0e38)
            hi = gl.minimum(_wred(gl.maximum(gl.maximum(gl.max(sx0, axis=1), gl.max(sx1, axis=1)), gl.maximum(gl.max(sx2, axis=1), gl.max(sx3, axis=1))), "max"), 3.0e38)
        elif SAMPLE_CL_PER_WARP == 8:
            lo = gl.maximum(_wred(gl.minimum(gl.min(sx0, axis=1), gl.min(sx1, axis=1)), "min"), -3.0e38)
            hi = gl.minimum(_wred(gl.maximum(gl.max(sx0, axis=1), gl.max(sx1, axis=1)), "max"), 3.0e38)
        else:
            lo = gl.maximum(_wred(gl.min(sx0, axis=1), "min"), -3.0e38)
            hi = gl.minimum(_wred(gl.max(sx0, axis=1), "max"), 3.0e38)
        clo = (lo * 0.0).to(gl.int32) + NSW
        chi = clo * 0
        for _ in gl.static_range(NVB5):
            mid = lo * 0.5 + hi * 0.5
            if SAMPLE_CL_PER_WARP == 16:
                c = _wred(
                    gl.sum((sx0 >= mid[:, None]).to(gl.int32), axis=1)
                    + gl.sum((sx1 >= mid[:, None]).to(gl.int32), axis=1)
                    + gl.sum((sx2 >= mid[:, None]).to(gl.int32), axis=1)
                    + gl.sum((sx3 >= mid[:, None]).to(gl.int32), axis=1),
                    "add",
                )
            elif SAMPLE_CL_PER_WARP == 8:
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
        LW: gl.constexpr = gl.BlockedLayout([W], [32], [W], [0])
        wt = scr.load(LW).to(gl.float32, bitcast=True)
        tmean = gl.sum(wt * (1.0 / W), axis=0)
        tmin = gl.min(wt, axis=0)
        tkey = gl.where(allrow, (0 * L).to(gl.uint32) + 0x007FFFFF, _to_key(tmean))
        tkey = gl.where(tkey > 0, tkey - 1, tkey)
        tret = _to_key(tmin)
        tret = gl.where(tret > 0, tret - 1, tret)

        cnt = gl.zeros([ROWS], gl.int32, LV)
        wpre = gl.zeros([ROWS], gl.int32, LV)
        total = 0 * L
        max_cnt = 0 * L
        tt = _unkey(tkey)
        if tkey > 0:
            cnt = _stream_pass_v7(rptr, ks, ke, ks4, tt, lst64, r, c4, wid, CAPW, W)
            wpre, total = _warp_exchange(scr, cnt, wid, LV, W)
            max_cnt = gl.max(scr.load(LW), axis=0)
            if (total < K) & (max_cnt <= CAPW) & (tret < tkey) & (tret > 0):
                tkey = tret
                tt = _unkey(tkey)
                cnt = _stream_pass_v7(rptr, ks, ke, ks4, tt, lst64, r, c4, wid, CAPW, W)
                gl.barrier()
                wpre, total = _warp_exchange(scr, cnt, wid, LV, W)
                max_cnt = gl.max(scr.load(LW), axis=0)

        if (tkey > 0) & (max_cnt <= CAPW):
            if total >= K:
                _reduce_two_halves_v8(
                    lst32, cnt, total, max_cnt, tkey, hist, scr, scr2, lst_small,
                    out_row, val_row, K, CAPW, W, COAL_EMIT, HAS_VALS,
                )
            else:
                E_LST: gl.constexpr = 16
                LR: gl.constexpr = gl.BlockedLayout([1, E_LST], [32, 1], [W, 1], [1, 0])
                rr = gl.arange(0, ROWS, layout=gl.SliceLayout(1, LR))
                ec = gl.arange(0, E_LST, layout=gl.SliceLayout(0, LR))
                lc = gl.convert_layout(cnt, gl.SliceLayout(1, LR))
                lwp = gl.convert_layout(wpre, gl.SliceLayout(1, LR))
                for h in gl.static_range(2 if CAPW > 512 else 1):
                    lj = (h * 16 + ec)[None, :] * 32 + (rr % 32)[:, None]
                    slot = (rr // 32)[:, None] * CAPW + gl.minimum(lj, CAPW - 1)
                    sel = lj < lc[:, None]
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
                    _exact_stream8(rptr + ks, L, hist, scr, scr2, out_row, val_row, K, 8, W, HAS_VALS)
        else:
            _exact_stream8(rptr + ks, L, hist, scr, scr2, out_row, val_row, K, 8, W, HAS_VALS)


def run_v8(lg, ks, ke, out, vals=None, k=2048, coal_emit=True, wpe=8):
    rows, width = lg.shape
    vptr = out if vals is None else vals
    vstride = out.stride(0) if vals is None else vals.stride(0)
    has_vals = vals is not None
    vec = 4 if lg.stride(0) % 4 == 0 else 1
    if width <= 4096:
        return _topk_prefill_reg_v8[(rows,)](
            lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
            K=k, N=4096, VEC=vec, HAS_VALS=has_vals, num_warps=8, waves_per_eu=wpe,
        )
    if width <= 8192:
        return _topk_prefill_reg_v8[(rows,)](
            lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
            K=k, N=8192, VEC=vec, HAS_VALS=has_vals, num_warps=16, waves_per_eu=wpe,
        )
    if width <= 16384:
        capw, scl, rmin, sig = 504, 4, 32, 4.5
    elif width <= 65536:
        capw, scl, rmin, sig = 1016, 4, 32, 5.0
    elif width <= 131072:
        capw, scl, rmin, sig = 1016, 8, 40, 5.0
    else:
        capw, scl, rmin, sig = 1016, 16, 48, 5.0
    return _topk_prefill_stream_v8[(rows,)](
        lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
        K=k, CAPW=capw, RMIN=rmin, RANK_SIGMAS=sig, SAMPLE_CL_PER_WARP=scl,
        COAL_EMIT=coal_emit, VEC=vec, HAS_VALS=has_vals, num_warps=8, waves_per_eu=wpe,
    )


if __name__ == "__main__":
    from bench_suite import PREFILL_SHAPES, check_prefill_exact, time_op, HBM_BW, LAUNCH_FLOOR_US
    dev = "cuda"

    def isa_info(name, comp):
        asm = comp.asm.get("amdgcn", "")
        def get(p):
            m = re.search(p, asm)
            return m.group(1) if m else "?"
        print(
            f"  ISA {name:18s}: VGPR={get(r'\.vgpr_count:\s+(\d+)'):>3s}(sp={get(r'\.vgpr_spill_count:\s+(\d+)')}) "
            f"SGPR={get(r'\.sgpr_count:\s+(\d+)'):>3s}(sp={get(r'\.sgpr_spill_count:\s+(\d+)')}) LDS={comp.metadata.shared:>6d}B",
            flush=True,
        )

    for N_test, nm in ((4096, "reg4k"), (8192, "reg8k"), (16384, "c504_s1k"), (32768, "c1016_s1k"), (93500, "c1016_s2k"), (248000, "c1016_s4k")):
        lg = torch.randn((32, ((N_test + 255) // 256) * 256), device=dev)[:, :N_test]
        ks = torch.zeros(32, dtype=torch.int32, device=dev)
        ke = torch.full((32,), N_test, dtype=torch.int32, device=dev)
        out = torch.empty((32, 2048), dtype=torch.int32, device=dev)
        c = run_v8(lg, ks, ke, out, coal_emit=True, wpe=8)
        torch.cuda.synchronize()
        assert check_prefill_exact(lg, ks, ke, out) == "OK"
        isa_info(nm, c)

    flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
    print("\n=== V8 PREFILL COLD-L2 (NBIN=256 BPT=1 + coal_emit=True + CAPW=1016 >16K) ===")
    print(f"{'tag':22s} {'M':>5s} {'ctx':>7s} {'med_us':>8s} {'min_us':>8s} {'roof_us':>8s} {'TB/s':>6s} {'%roof':>6s} {'chk'}")
    for M, ctx, layout, tag in PREFILL_SHAPES:
        g = torch.Generator(device=dev).manual_seed(42)
        cols = ((ctx + 255) // 256) * 256
        lg = torch.randn((M, cols), device=dev, generator=g)[:, :ctx]
        ks = torch.zeros(M, dtype=torch.int32, device=dev)
        ke = torch.arange(ctx - M + 1, ctx + 1, dtype=torch.int32, device=dev).clamp(min=1) if layout == "causal" else torch.full((M,), ctx, dtype=torch.int32, device=dev)
        out = torch.empty((M, 2048), dtype=torch.int32, device=dev)
        fn = lambda: run_v8(lg, ks, ke, out, coal_emit=True, wpe=8)
        fn()
        torch.cuda.synchronize()
        chk = check_prefill_exact(lg, ks, ke, out)
        med, mn = time_op(fn, flush, warmup=3, iters=12)
        byt = 4.0 * float((ke - ks).sum().item()) + 4.0 * M * 2048
        roof = max(LAUNCH_FLOOR_US, byt / HBM_BW * 1e6)
        print(f"{tag:22s} {M:5d} {ctx:7d} {med:8.2f} {mn:8.2f} {roof:8.2f} {byt/(med*1e-6)/1e12:6.2f} {100*roof/med:5.1f}% {chk}", flush=True)
