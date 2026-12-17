"""Ablate sample, _reduce_lst, _kth_fast_v4, and _emit_fast cost on 6781x16384!"""
import re
import sys
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.standard import _sum_combine

sys.path.insert(0, "/workspace/moe_work/opt_1215/topk")
from proto_prefill import NBIN, NVB, _INT_MAX, _to_key, _unkey, _wred, _wscan_ex, _warp_exchange, _pick
from proto_prefill_v4 import _chain_fast, _kth_fast_v4, _emit_fast, _stream_pass


@gluon.jit
def _ablate_phases(
    logits_ptr, ks_ptr, ke_ptr, out_ptr, stride0, out_stride0,
    PHASE: gl.constexpr, K: gl.constexpr, CAPW: gl.constexpr, num_warps: gl.constexpr,
):
    """PHASE 1: sample only. PHASE 2: sample + stream. PHASE 3: sample + stream + load_lst + kmin/kmax. PHASE 4: + _kth_fast_v4. PHASE 5: full (+ _emit_fast)."""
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
    hist = gl.allocate_shared_memory(gl.int32, [2 * NBIN], SL)
    hist2d = hist.reshape([2 * ROWS, NBIN // ROWS]).slice(0, ROWS)
    scr = gl.allocate_shared_memory(gl.int32, [W], SL)
    scr2 = gl.allocate_shared_memory(gl.int32, [4], SL)
    lst_small = gl.allocate_shared_memory(gl.int32, [128], SL)

    r = gl.arange(0, ROWS, layout=LV)
    c4 = gl.arange(0, 4, layout=gl.SliceLayout(0, X4))
    wid = r // 32
    lane = r % 32
    sbase = gl.multiple_of(((lane * W + wid) * ((L - 8) // (ROWS - 1))) & ~3, 4)
    sx0 = gl.amd.gfx1250.buffer_load(rptr, ks4 + sbase[:, None] + c4[None, :])
    sx1 = gl.amd.gfx1250.buffer_load(rptr, ks4 + (sbase + 4)[:, None] + c4[None, :])
    if PHASE >= 4:
        hist.slice(0, NBIN).store(gl.zeros([NBIN], gl.int32, gl.BlockedLayout([NBIN // ROWS], [32], [W], [0])))
    NSW: gl.constexpr = 32 * 8
    pw = gl.fdiv((K * NSW) + 0.0 * L, L.to(gl.float32))
    vw = pw * (1.0 / W) - pw * gl.fdiv(K + 0.0 * L, L.to(gl.float32)) * (1.0 / W)
    sw = vw * gl.rsqrt(gl.maximum(vw, 1e-12))
    rankw = gl.minimum(gl.maximum((pw + 5.0 * sw).to(gl.int32) + 1, 4), NSW)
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
    if PHASE == 1:
        gl.store(out_row, tt.to(gl.int32, bitcast=True))
    else:
        cnt = _stream_pass(rptr, ks, ke, ks4, tt, lst64, r, c4, wid, lane, CAPW, True, W)
        gl.barrier()
        _wpre, total = _warp_exchange(scr, cnt, wid, LV, W)
        gl.barrier()
        if PHASE == 2:
            gl.store(out_row, total)
        else:
            E_LST: gl.constexpr = (CAPW + 31) // 32
            LR: gl.constexpr = gl.BlockedLayout([1, E_LST], [32, 1], [W, 1], [1, 0])
            rr = gl.arange(0, ROWS, layout=gl.SliceLayout(1, LR))
            ec = gl.arange(0, E_LST, layout=gl.SliceLayout(0, LR))
            rwid = rr // 32
            rlane = rr % 32
            lc = gl.convert_layout(cnt, gl.SliceLayout(1, LR))
            lj = ec[None, :] * 32 + rlane[:, None]
            slot = rwid[:, None] * CAPW + gl.minimum(lj, CAPW - 1)
            sel = lj < lc[:, None]
            ent = gl.reshape(lst64.gather(gl.reshape(slot, [slot.numel]), 0), slot.shape)
            xv = ent.to(gl.uint32).to(gl.float32, bitcast=True)
            lidx = (ent >> 32).to(gl.int32)
            lk = gl.where(sel, _to_key(xv), 0)
            if PHASE == 3:
                gl.store(out_row, gl.max(lk).to(gl.int32) + gl.sum(lidx))
            elif PHASE == 4:
                T_fin, neq_fin = _kth_fast_v4(lk, sel, K + 0 * total, hist, hist2d, scr, scr2, lst_small, rwid, rlane, W)
                gl.store(out_row, T_fin.to(gl.int32) + neq_fin)
            else:
                T_fin, neq_fin = _kth_fast_v4(lk, sel, K + 0 * total, hist, hist2d, scr, scr2, lst_small, rwid, rlane, W)
                _emit_fast(lk, sel, lidx, xv, T_fin, neq_fin, out_row, out_row, scr, rwid, K, W, False)


if __name__ == "__main__":
    dev = "cuda"
    flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
    M, ctx = 6781, 16384
    x = torch.randn((M, ctx), device=dev)
    ks = torch.zeros(M, dtype=torch.int32, device=dev)
    ke = torch.full((M,), ctx, dtype=torch.int32, device=dev)
    out = torch.empty((M, 2048), dtype=torch.int32, device=dev)
    for ph, lbl in [(1, "P1_sample_only"), (2, "P2_+stream"), (3, "P3_+load_lst"), (4, "P4_+kth_fast"), (5, "P5_+emit_full")]:
        fn = lambda: _ablate_phases[(M,)](x, ks, ke, out, x.stride(0), out.stride(0), PHASE=ph, K=2048, CAPW=504, num_warps=8, waves_per_eu=8)
        c = fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(10):
            flush.fill_(1)
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record(); fn(); e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3)
        ts.sort()
        asm = c.asm["amdgcn"]
        vg = re.search(r"\.vgpr_count:\s+(\d+)", asm).group(1)
        sg = re.search(r"\.sgpr_count:\s+(\d+)", asm).group(1)
        ss = re.search(r"\.sgpr_spill_count:\s+(\d+)", asm).group(1)
        print(f"  {lbl:18s}: med={ts[5]:6.1f} us  VGPR={vg:>3s} SGPR={sg:>3s}(sp={ss}) LDS={c.metadata.shared:>6d}B", flush=True)
