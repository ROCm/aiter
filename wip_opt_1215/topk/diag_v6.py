import re, sys, torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
sys.path.insert(0, "/workspace/moe_work/opt_1215/topk")
from proto_prefill import NVB, _INT_MAX, _to_key, _unkey, _wred, _warp_exchange
from proto_prefill_v5 import NBIN, _chain_fast, _pick10, _hist_add_masked
from proto_prefill_v6 import _stream_pass_v6, _kth_fast_v6

@gluon.jit
def _diag_v6_phases(
    logits_ptr, ks_ptr, ke_ptr, out_ptr, stat_ptr, stride0, out_stride0,
    PHASE: gl.constexpr, SAMPLE_CL_PER_WARP: gl.constexpr, CAPW: gl.constexpr,
    K: gl.constexpr, num_warps: gl.constexpr,
):
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    X4: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [W, 1], [1, 0])
    LV: gl.constexpr = gl.SliceLayout(1, X4)
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    row = gl.program_id(0)
    ks = gl.load(ks_ptr + row)
    ke = gl.maximum(gl.load(ke_ptr + row), ks)
    L = ke - ks
    rptr = logits_ptr + row.to(gl.int64) * gl.multiple_of(stride0, 4)
    out_row = out_ptr + row.to(gl.int64) * out_stride0
    ks4 = gl.multiple_of(ks & ~3, 4)
    lst64 = gl.allocate_shared_memory(gl.int64, [4096], SL)
    lst32 = lst64.reinterpret(gl.int32, [8192], SL)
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
    grp = lane // 8
    in_cl = (lane % 8) * 4
    if PHASE >= 4:
        hist.store(gl.zeros([NBIN], gl.int32, gl.BlockedLayout([NBIN // ROWS], [32], [W], [0])))
    NCL: gl.constexpr = SAMPLE_CL_PER_WARP * W
    step = ((L - 32) // (NCL - 1)) & ~3
    cl0 = grp * W + wid
    sb0 = gl.multiple_of(cl0 * step + in_cl, 4)
    sx0 = gl.amd.gfx1250.buffer_load(rptr, ks4 + sb0[:, None] + c4[None, :])
    cl1 = (grp + 4) * W + wid
    sb1 = gl.multiple_of(cl1 * step + in_cl, 4)
    sx1 = gl.amd.gfx1250.buffer_load(rptr, ks4 + sb1[:, None] + c4[None, :])
    NSW: gl.constexpr = SAMPLE_CL_PER_WARP * 32
    pw = gl.fdiv((K * NSW) + 0.0 * L, L.to(gl.float32))
    vw = pw * (1.0 / W) - pw * gl.fdiv(K + 0.0 * L, L.to(gl.float32)) * (1.0 / W)
    sw = vw * gl.rsqrt(gl.maximum(vw, 1e-12))
    rankw = gl.minimum(gl.maximum((pw + 4.5 * sw).to(gl.int32) + 1, 4), NSW)
    lo = gl.maximum(_wred(gl.minimum(gl.min(sx0, axis=1), gl.min(sx1, axis=1)), "min"), -3.0e38)
    hi = gl.minimum(_wred(gl.maximum(gl.max(sx0, axis=1), gl.max(sx1, axis=1)), "max"), 3.0e38)
    clo = (lo * 0.0).to(gl.int32) + NSW
    chi = clo * 0
    for _ in gl.static_range(NVB):
        mid = lo * 0.5 + hi * 0.5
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
    tt = gl.sum(wt * (1.0 / W), axis=0)
    tkey = _to_key(tt)
    if PHASE == 1:
        gl.store(stat_ptr + row, tkey.to(gl.int32))
    else:
        cnt, vmax = _stream_pass_v6(rptr, ks, ke, ks4, tt, lst64, r, c4, wid, CAPW, W)
        scr_max.scatter(_to_key(_wred(vmax, "max")).to(gl.int32, bitcast=True), wid, 0)
        wpre, total = _warp_exchange(scr, cnt, wid, LV, W)
        LW: gl.constexpr = gl.BlockedLayout([W], [32], [W], [0])
        max_cnt = gl.max(scr.load(LW), axis=0)
        kmax = gl.max(scr_max.load(LW).to(gl.uint32, bitcast=True), axis=0)
        if PHASE == 2:
            # pack (max_cnt > CAPW) | ((total < K) << 1)
            gl.store(stat_ptr + row, (max_cnt > CAPW).to(gl.int32) | ((total < K).to(gl.int32) << 1) | (max_cnt << 4))
        else:
            E_LST: gl.constexpr = 16
            LR: gl.constexpr = gl.BlockedLayout([1, E_LST], [32, 1], [W, 1], [1, 0])
            rr = gl.arange(0, ROWS, layout=gl.SliceLayout(1, LR))
            ec = gl.arange(0, E_LST, layout=gl.SliceLayout(0, LR))
            rwid = rr // 32
            rlane = rr % 32
            lc = gl.convert_layout(cnt, gl.SliceLayout(1, LR))
            lj = ec[None, :] * 32 + rlane[:, None]
            slot = rwid[:, None] * CAPW + gl.minimum(lj, CAPW - 1)
            sel = lj < lc[:, None]
            xv = gl.reshape(lst32.gather(gl.reshape(2 * slot, [slot.numel]), 0), slot.shape).to(gl.float32, bitcast=True)
            lk = gl.where(sel, _to_key(xv), 0)
            T_fin, neq_fin = _kth_fast_v6(lk, xv, sel, K + 0 * total, tkey, kmax, hist, hist2d, scr, scr2, lst_small, rwid, rlane, W)
            if PHASE == 4:
                gl.store(stat_ptr + row, T_fin.to(gl.int32))
            else:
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
                gl.amd.gfx1250.buffer_store(lidx, out_row, pos, mask=keep & (pos < K))

dev = "cuda"
flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
for M, ctx in [(6781, 16384), (6892, 93500)]:
    print(f"\n=== DIAG V6 {M}x{ctx} ===")
    g = torch.Generator(device=dev).manual_seed(42)
    x = torch.randn((M, ((ctx+255)//256)*256), device=dev, generator=g)[:, :ctx]
    ks = torch.zeros(M, dtype=torch.int32, device=dev)
    ke = torch.arange(ctx - M + 1, ctx + 1, dtype=torch.int32, device=dev)
    out = torch.empty((M, 2048), dtype=torch.int32, device=dev)
    st = torch.empty(M, dtype=torch.int32, device=dev)
    for ph, lbl in [(1, "P1_CL_sample"), (2, "P2_+stream64"), (4, "P4_+kth_v6"), (5, "P5_+emit")]:
        fn = lambda: _diag_v6_phases[(M,)](x, ks, ke, out, st, x.stride(0), out.stride(0), PHASE=ph, SAMPLE_CL_PER_WARP=8, CAPW=504, K=2048, num_warps=8, waves_per_eu=8)
        fn(); torch.cuda.synchronize()
        extra = ""
        if ph == 2:
            ovf = int((st & 1).sum()); und = int(((st >> 1) & 1).sum()); mx = int((st >> 4).max())
            extra = f" ovf={ovf} und={und} max_warp_cnt={mx}"
        ts = []
        for _ in range(8):
            flush.fill_(1)
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record(); fn(); e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1)*1e3)
        ts.sort()
        print(f"  {lbl:16s}: med={ts[4]:6.1f} us{extra}", flush=True)
