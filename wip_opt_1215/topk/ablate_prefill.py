"""Phase-by-phase microsecond breakdown of prefill top-k on 6892x93.5k and 6781x16k."""
import re
import sys
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.language.standard import _sum_combine

sys.path.insert(0, "/workspace/moe_work/opt_1215/topk")
from proto_prefill import NBIN, _to_key, _wred, _wscan_ex, _warp_exchange, _pick
from proto_prefill_v4 import _compact4_x4_fast, _kth_fast_v4, _emit_fast


@gluon.jit
def _ablate_stream_only(
    ptr, out_ptr, stride0, L, thr,
    CAPW: gl.constexpr, MODE: gl.constexpr, num_warps: gl.constexpr,
):
    """MODE 0: load only. MODE 1: load + count x>thr (no LDS). MODE 2: load + compact to LDS (lane junk). MODE 3: load + compact (warp junk). MODE 4: load + compact ONLY when warp has hits? (check atomic_scatter_xchg mask)."""
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    CH: gl.constexpr = ROWS * 16
    X4: gl.constexpr = gl.BlockedLayout([1, 4], [32, 1], [W, 1], [1, 0])
    LV: gl.constexpr = gl.SliceLayout(1, X4)
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    row = gl.program_id(0)
    rptr = ptr + row.to(gl.int64) * gl.multiple_of(stride0, 4)
    r = gl.arange(0, ROWS, layout=LV)
    c4 = gl.arange(0, 4, layout=gl.SliceLayout(0, X4))
    wid = r // 32
    lane = r % 32
    gv = r * 4
    vo = gv[:, None] + c4[None, :]
    lst64 = gl.allocate_shared_memory(gl.int64, [4096], SL)
    cnt = gl.zeros([ROWS], gl.int32, LV)
    for c0 in range(0, L, CH):
        c0a = gl.multiple_of(c0, 4)
        o0 = gl.multiple_of(c0a + 0 * ROWS * 4, 4)
        o1 = gl.multiple_of(c0a + 1 * ROWS * 4, 4)
        o2 = gl.multiple_of(c0a + 2 * ROWS * 4, 4)
        o3 = gl.multiple_of(c0a + 3 * ROWS * 4, 4)
        x0 = gl.amd.gfx1250.buffer_load(rptr, o0 + vo, mask=(o0 + gv < L)[:, None], other=float("nan"))
        x1 = gl.amd.gfx1250.buffer_load(rptr, o1 + vo, mask=(o1 + gv < L)[:, None], other=float("nan"))
        x2 = gl.amd.gfx1250.buffer_load(rptr, o2 + vo, mask=(o2 + gv < L)[:, None], other=float("nan"))
        x3 = gl.amd.gfx1250.buffer_load(rptr, o3 + vo, mask=(o3 + gv < L)[:, None], other=float("nan"))
        if MODE == 0:
            cnt += gl.sum((x0 + x1 + x2 + x3).to(gl.int32), axis=1)
        elif MODE == 1:
            cnt += (
                gl.sum((x0 > thr).to(gl.int32), axis=1)
                + gl.sum((x1 > thr).to(gl.int32), axis=1)
                + gl.sum((x2 > thr).to(gl.int32), axis=1)
                + gl.sum((x3 > thr).to(gl.int32), axis=1)
            )
        elif MODE == 2:
            cnt = _compact4_x4_fast(x0, x1, x2, x3, o0 + vo, o1 + vo, o2 + vo, o3 + vo, thr, cnt, lst64, wid, lane, CAPW, False)
        elif MODE == 3:
            cnt = _compact4_x4_fast(x0, x1, x2, x3, o0 + vo, o1 + vo, o2 + vo, o3 + vo, thr, cnt, lst64, wid, lane, CAPW, True)
        elif MODE == 4:
            # Skip LDS write for rejected elements via atomic_scatter_xchg(..., mask=m)!
            m0, m1, m2, m3 = x0 > thr, x1 > thr, x2 > thr, x3 > thr
            m0i, m1i, m2i, m3i = m0.to(gl.int32), m1.to(gl.int32), m2.to(gl.int32), m3.to(gl.int32)
            p0 = gl.associative_scan(m0i, 1, _sum_combine) - m0i
            p1 = gl.associative_scan(m1i, 1, _sum_combine) - m1i
            p2 = gl.associative_scan(m2i, 1, _sum_combine) - m2i
            p3 = gl.associative_scan(m3i, 1, _sum_combine) - m3i
            n0, n1, n2, n3 = gl.sum(m0i, axis=1), gl.sum(m1i, axis=1), gl.sum(m2i, axis=1), gl.sum(m3i, axis=1)
            ex, tot = _wscan_ex(n0 + n1 + n2 + n3)
            b0 = wid * CAPW + cnt + ex
            b1, b2, b3 = b0 + n0, b0 + n0 + n1, b0 + n0 + n1 + n2
            cap_hi = (wid * CAPW + (CAPW - 1))[:, None]
            e0 = x0.to(gl.uint32, bitcast=True).to(gl.int64) | ((o0 + vo).to(gl.int64) << 32)
            e1 = x1.to(gl.uint32, bitcast=True).to(gl.int64) | ((o1 + vo).to(gl.int64) << 32)
            e2 = x2.to(gl.uint32, bitcast=True).to(gl.int64) | ((o2 + vo).to(gl.int64) << 32)
            e3 = x3.to(gl.uint32, bitcast=True).to(gl.int64) | ((o3 + vo).to(gl.int64) << 32)
            lst64.atomic_scatter_xchg(gl.reshape(e0, [e0.numel]), gl.reshape(gl.minimum(b0[:, None] + p0, cap_hi), [e0.numel]), 0, mask=gl.reshape(m0, [e0.numel]))
            lst64.atomic_scatter_xchg(gl.reshape(e1, [e1.numel]), gl.reshape(gl.minimum(b1[:, None] + p1, cap_hi), [e1.numel]), 0, mask=gl.reshape(m1, [e1.numel]))
            lst64.atomic_scatter_xchg(gl.reshape(e2, [e2.numel]), gl.reshape(gl.minimum(b2[:, None] + p2, cap_hi), [e2.numel]), 0, mask=gl.reshape(m2, [e2.numel]))
            lst64.atomic_scatter_xchg(gl.reshape(e3, [e3.numel]), gl.reshape(gl.minimum(b3[:, None] + p3, cap_hi), [e3.numel]), 0, mask=gl.reshape(m3, [e3.numel]))
            cnt = cnt + tot
        elif MODE == 5:
            # 2-pass histogram-free / NO LDS compact! Just stream 1-level 2048-bin histogram directly on ALL elements!
            pass
    if MODE >= 2:
        gl.store(out_ptr + row, gl.sum(cnt) + lst64.gather(gl.zeros([1], gl.int32, gl.BlockedLayout([1], [32], [W], [0])), 0).to(gl.int32).sum())
    else:
        gl.store(out_ptr + row, gl.sum(cnt))


if __name__ == "__main__":
    dev = "cuda"
    flush = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
    for M, ctx, thr in [(6892, 93500, 1.85), (6781, 16384, 0.98)]:
        print(f"\n=== ABLATE {M}x{ctx} (thr={thr}) ===")
        x = torch.randn((M, ((ctx + 255) // 256) * 256), device=dev)[:, :ctx]
        o = torch.empty(M, dtype=torch.int32, device=dev)
        byt = M * ctx * 4
        for mode, lbl in [
            (0, "M0_load_only"),
            (1, "M1_load+cmp"),
            (2, "M2_compact_lanejunk"),
            (3, "M3_compact_warpjunk"),
            (4, "M4_compact_xchg_mask"),
        ]:
            for nw in (8, 4):
                fn = lambda: _ablate_stream_only[(M,)](x, o, x.stride(0), ctx, thr, CAPW=504, MODE=mode, num_warps=nw, waves_per_eu=8)
                c = fn()
                torch.cuda.synchronize()
                ts = []
                for _ in range(8):
                    flush.fill_(1)
                    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
                    e0.record(); fn(); e1.record()
                    torch.cuda.synchronize()
                    ts.append(e0.elapsed_time(e1) * 1e3)
                ts.sort()
                med = ts[4]
                bw = byt / (med * 1e-6) / 1e12
                asm = c.asm["amdgcn"]
                vg = re.search(r"\.vgpr_count:\s+(\d+)", asm).group(1)
                sp = re.search(r"\.vgpr_spill_count:\s+(\d+)", asm).group(1)
                ss = re.search(r"\.sgpr_spill_count:\s+(\d+)", asm).group(1)
                print(f"  {lbl:22s} W={nw}: med={med:6.1f} us  BW={bw:5.2f} TB/s ({100*bw/17:4.1f}%) VGPR={vg}(sp={sp}) SGPR_sp={ss}", flush=True)
