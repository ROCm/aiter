"""Fast diagnostic & v2 prototype for Gluon prefill top-k: verifies b128 vectorization, 0 overflows, 0 spills, waves_per_eu."""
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
    _topk_prefill_reg_kernel,
)


@gluon.jit
def _load_vec4(seg_ptr, base, gv, L, VPT: gl.constexpr, W: gl.constexpr):
    """Coalesced buffer_load_b128 (VPT/4 groups of 4 floats per lane), NaN past L."""
    ROWS: gl.constexpr = 32 * W
    LX: gl.constexpr = gl.BlockedLayout([1, VPT], [32, 1], [W, 1], [1, 0])
    NG: gl.constexpr = VPT // 4
    X3: gl.constexpr = gl.BlockedLayout([1, NG, 4], [32, 1, 1], [W, 1, 1], [2, 1, 0])
    # gv has shape [ROWS, NG] = base group offset per lane & group (multiple of 4)
    c4 = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, X3)))[None, None, :]
    g = base + gv
    off3 = g[:, :, None] + c4
    # Mask by group start (wide b128 load!), then NaN-mask tail elements if L % 4 != 0
    x3 = gl.amd.gfx1250.buffer_load(seg_ptr, off3, mask=(g < L)[:, :, None], other=float("nan"))
    x = gl.convert_layout(gl.reshape(x3, [ROWS, VPT]), LX, assert_trivial=True)
    idx = gl.convert_layout(gl.reshape(off3, [ROWS, VPT]), LX, assert_trivial=True)
    if base + ROWS * VPT > L:
        x = gl.where(idx < L, x, float("nan"))
    return x, idx


@gluon.jit
def _compact_v2(x, thr, base, idx, lst64, wid, lane, CAPW: gl.constexpr, WARP_JUNK: gl.constexpr):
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
def _topk_prefill_reg_v2(
    logits_ptr, ks_ptr, ke_ptr, out_ptr, val_ptr,
    stride0, out_stride0, val_stride0,
    K: gl.constexpr, N: gl.constexpr, HAS_VALS: gl.constexpr, num_warps: gl.constexpr,
):
    """Single-pass in-register prefill top-k with true buffer_load_b128 for width <= N."""
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    E: gl.constexpr = N // ROWS
    NG: gl.constexpr = E // 4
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
        X3: gl.constexpr = gl.BlockedLayout([1, NG, 4], [32, 1, 1], [W, 1, 1], [2, 1, 0])
        L2: gl.constexpr = gl.BlockedLayout([1, E], [32, 1], [W, 1], [1, 0])
        r = gl.arange(0, ROWS, layout=gl.SliceLayout(1, gl.SliceLayout(2, X3)))
        g = gl.arange(0, NG, layout=gl.SliceLayout(0, gl.SliceLayout(2, X3)))
        c4 = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, X3)))
        gv = g[None, :] * (ROWS * 4) + r[:, None] * 4
        off3 = gv[:, :, None] + c4[None, None, :]
        x3 = gl.amd.gfx1250.buffer_load(seg_ptr, off3, mask=(gv < L)[:, :, None], other=float("-inf"))
        x = gl.convert_layout(gl.reshape(x3, [ROWS, E]), L2, assert_trivial=True)
        idx = gl.convert_layout(gl.reshape(off3, [ROWS, E]), L2, assert_trivial=True)
        valid = idx < L
        kx = _to_key(x)
        gl.barrier()
        T, neq = _kth_fast_2d(kx, valid, K + 0 * L, hist, hist2d, scr, scr2, lst_small, W)
        rr = gl.arange(0, ROWS, layout=gl.SliceLayout(1, L2))
        _emit_2d(kx, valid, idx, x, T, neq, out_row, val_row, scr, rr // 32, K, W, HAS_VALS)


@gluon.jit
def _topk_prefill_stream_v2(
    logits_ptr, ks_ptr, ke_ptr, out_ptr, val_ptr,
    stride0, out_stride0, val_stride0,
    K: gl.constexpr, VPT: gl.constexpr, CAPW: gl.constexpr,
    TGT_NUM: gl.constexpr, RMIN: gl.constexpr, RANK_SIGMAS: gl.constexpr,
    WARP_JUNK: gl.constexpr, HAS_VALS: gl.constexpr, num_warps: gl.constexpr,
):
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    CH: gl.constexpr = ROWS * VPT
    NG: gl.constexpr = VPT // 4
    LX: gl.constexpr = gl.BlockedLayout([1, VPT], [32, 1], [W, 1], [1, 0])
    LV: gl.constexpr = gl.SliceLayout(1, LX)
    X3: gl.constexpr = gl.BlockedLayout([1, NG, 4], [32, 1, 1], [W, 1, 1], [2, 1, 0])
    LS: gl.constexpr = gl.BlockedLayout([1, 8], [32, 1], [W, 1], [1, 0])
    LS3: gl.constexpr = gl.BlockedLayout([1, 2, 4], [32, 1, 1], [W, 1, 1], [2, 1, 0])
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
        LST64_N: gl.constexpr = 4096 if W * CAPW + 64 <= 4096 else 8192
        lst64 = gl.allocate_shared_memory(gl.int64, [LST64_N], SL)
        hist = gl.allocate_shared_memory(gl.int32, [NBIN], SL)
        hist2d = hist.reshape([ROWS, NBIN // ROWS])
        scr = gl.allocate_shared_memory(gl.int32, [W], SL)
        scr2 = gl.allocate_shared_memory(gl.int32, [4], SL)
        lst_small = gl.allocate_shared_memory(gl.int32, [128], SL)

        # ---- 1. Sample 256*8 = 2048 values with wide buffer_load_b128 (2 per lane) ----
        rs = gl.arange(0, ROWS, layout=gl.SliceLayout(1, gl.SliceLayout(2, LS3)))
        g2 = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(2, LS3)))
        c4s = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, LS3)))
        swid = rs // 32
        start = (((rs % 32) * W + swid) * ((L - 8) // (ROWS - 1))) & ~3
        soff3 = start[:, None, None] + g2[None, :, None] * 4 + c4s[None, None, :]
        sx3 = gl.amd.gfx1250.buffer_load(seg_ptr, soff3)
        sx = gl.convert_layout(gl.reshape(sx3, [ROWS, 8]), LS, assert_trivial=True)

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
        scr.scatter(lo.to(gl.int32, bitcast=True), gl.convert_layout(swid, gl.SliceLayout(1, LS)), 0)
        gl.barrier()
        wt = scr.load(gl.BlockedLayout([W], [32], [W], [0])).to(gl.float32, bitcast=True)
        tmean = gl.sum(wt * (1.0 / W), axis=0)
        tkey = gl.where(allrow, (0 * L).to(gl.uint32) + 0x007FFFFF, _to_key(tmean))
        tkey = gl.where(tkey > 0, tkey - 1, tkey)
        tt = _unkey(tkey)

        # ---- 2. Barrier-free double-buffered coalesced buffer_load_b128 streaming ----
        r = gl.arange(0, ROWS, layout=LV)
        wid = r // 32
        lane = r % 32
        rg = gl.arange(0, ROWS, layout=gl.SliceLayout(1, gl.SliceLayout(2, X3)))
        gg = gl.arange(0, NG, layout=gl.SliceLayout(0, gl.SliceLayout(2, X3)))
        gv = gg[None, :] * (ROWS * 4) + rg[:, None] * 4
        cnt = gl.zeros([ROWS], gl.int32, LV)
        if tkey > 0:
            NCH = gl.cdiv(L, CH)
            x_cur, idx_cur = _load_vec4(seg_ptr, 0 * L, gv, L, VPT, W)
            for ch in range(NCH - 1):
                x_nxt, idx_nxt = _load_vec4(seg_ptr, (ch + 1) * CH, gv, L, VPT, W)
                cnt = _compact_v2(x_cur, tt, cnt[:, None], idx_cur, lst64, wid[:, None], lane, CAPW, WARP_JUNK)
                x_cur = x_nxt
                idx_cur = idx_nxt
            cnt = _compact_v2(x_cur, tt, cnt[:, None], idx_cur, lst64, wid[:, None], lane, CAPW, WARP_JUNK)

        gl.barrier()
        wpre, total = _warp_exchange(scr, cnt, wid, LV, W)
        max_cnt = gl.max(cnt, axis=0)
        gl.barrier()

        # ---- 3. Fast select from LDS list ----
        if (tkey > 0) & (max_cnt <= CAPW):
            E_LST: gl.constexpr = (CAPW + 31) // 32
            if total >= K:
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
                    x, idx = _load_vec4(seg_ptr, ch * CH, gv, L, VPT, W)
                    p = (idx < L) & (x == tt)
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
            _exact_stream_select(
                seg_ptr, L, hist, hist2d, scr, scr2, out_row, val_row, K, VPT, W, HAS_VALS
            )


def run_v2(lg, ks, ke, out, vals=None, k=2048, vpt=8, warp_junk=True, wpe=8):
    rows, width = lg.shape
    vptr = out if vals is None else vals
    vstride = out.stride(0) if vals is None else vals.stride(0)
    has_vals = vals is not None
    if width <= 4096:
        return _topk_prefill_reg_v2[(rows,)](
            lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
            K=k, N=4096, HAS_VALS=has_vals, num_warps=8, waves_per_eu=wpe,
        )
    if width <= 8192:
        return _topk_prefill_reg_v2[(rows,)](
            lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
            K=k, N=8192, HAS_VALS=has_vals, num_warps=16, waves_per_eu=wpe,
        )
    capw = 504 if width <= 65536 else 1016
    rmin = 32 if width <= 65536 else 32
    return _topk_prefill_stream_v2[(rows,)](
        lg, ks, ke, out, vptr, lg.stride(0), out.stride(0), vstride,
        K=k, VPT=vpt, CAPW=capw, TGT_NUM=24, RMIN=rmin, RANK_SIGMAS=5.0,
        WARP_JUNK=warp_junk, HAS_VALS=has_vals, num_warps=8, waves_per_eu=wpe,
    )


if __name__ == "__main__":
    from bench_suite import PREFILL_SHAPES, check_prefill_exact, time_op, HBM_BW, LAUNCH_FLOOR_US
    dev = "cuda"

    def isa_info(name, comp):
        asm = comp.asm.get("amdgcn", "")
        get = lambda p: (re.search(p, asm).group(1) if re.search(p, asm) else "?")
        b128 = len(re.findall(r"\bbuffer_load_b128\b", asm))
        b32 = len(re.findall(r"\bbuffer_load_b32\b", asm))
        nb = len(re.findall(r"\bs_barrier_wait\b", asm))
        print(
            f"  ISA {name:18s}: VGPR={get(r'\\.vgpr_count:\\s+(\\d+)'):>3s} "
            f"(spill={get(r'\\.vgpr_spill_count:\\s+(\\d+)')}) "
            f"SGPR={get(r'\\.sgpr_count:\\s+(\\d+)'):>3s} "
            f"(spill={get(r'\\.sgpr_spill_count:\\s+(\\d+)')}) "
            f"LDS={comp.metadata.shared:>6d}B b128={b128:>2d} b32={b32:>2d} bar={nb:>2d}",
            flush=True,
        )

    for N_test, nm in ((4096, "reg4k"), (8192, "reg8k"), (32768, "str_cap504"), (93500, "str_cap1016")):
        lg = torch.randn((32, N_test), device=dev)
        ks = torch.zeros(32, dtype=torch.int32, device=dev)
        ke = torch.full((32,), N_test, dtype=torch.int32, device=dev)
        out = torch.empty((32, 2048), dtype=torch.int32, device=dev)
        c = run_v2(lg, ks, ke, out, wpe=8)
        torch.cuda.synchronize()
        assert check_prefill_exact(lg, ks, ke, out) == "OK"
        isa_info(nm, c)

    flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
    for wj in (False, True):
        print(f"\n=== V2 PREFILL COLD-L2 (WARP_JUNK={wj}, wpe=8) ===")
        print(f"{'tag':22s} {'M':>5s} {'ctx':>7s} {'med_us':>8s} {'min_us':>8s} {'roof_us':>8s} {'TB/s':>6s} {'%roof':>6s} {'chk'}")
        for M, ctx, layout, tag in PREFILL_SHAPES:
            g = torch.Generator(device=dev).manual_seed(42)
            cols = ((ctx + 255) // 256) * 256
            lg = torch.randn((M, cols), device=dev, generator=g)[:, :ctx]
            ks = torch.zeros(M, dtype=torch.int32, device=dev)
            ke = torch.arange(ctx - M + 1, ctx + 1, dtype=torch.int32, device=dev).clamp(min=1) if layout == "causal" else torch.full((M,), ctx, dtype=torch.int32, device=dev)
            out = torch.empty((M, 2048), dtype=torch.int32, device=dev)
            fn = lambda: run_v2(lg, ks, ke, out, warp_junk=wj, wpe=8)
            fn()
            torch.cuda.synchronize()
            chk = check_prefill_exact(lg, ks, ke, out)
            med, mn = time_op(fn, flush, warmup=3, iters=12)
            byt = 4.0 * float((ke - ks).sum().item()) + 4.0 * M * 2048
            roof = max(LAUNCH_FLOOR_US, byt / HBM_BW * 1e6)
            print(f"{tag:22s} {M:5d} {ctx:7d} {med:8.2f} {mn:8.2f} {roof:8.2f} {byt/(med*1e-6)/1e12:6.2f} {100*roof/med:5.1f}% {chk}", flush=True)
