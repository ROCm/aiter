import sys, torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
sys.path.insert(0, "/workspace/moe_work/opt_1215/topk")
from proto_prefill import NVB, _to_key, _unkey, _wred

@gluon.jit
def _diag_sample(logits_ptr, stride0, L, out_t, out_tot, out_maxw, K: gl.constexpr, TGT_NUM: gl.constexpr, RMIN: gl.constexpr, RANK_SIGMAS: gl.constexpr, num_warps: gl.constexpr):
    W: gl.constexpr = num_warps
    ROWS: gl.constexpr = 32 * W
    LS: gl.constexpr = gl.BlockedLayout([1, 8], [32, 1], [W, 1], [1, 0])
    LS3: gl.constexpr = gl.BlockedLayout([1, 2, 4], [32, 1, 1], [W, 1, 1], [2, 1, 0])
    SL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    row = gl.program_id(0)
    seg_ptr = logits_ptr + row.to(gl.int64) * gl.multiple_of(stride0, 4)
    scr = gl.allocate_shared_memory(gl.int32, [W], SL)
    rs = gl.arange(0, ROWS, layout=gl.SliceLayout(1, gl.SliceLayout(2, LS3)))
    g2 = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(2, LS3)))
    c4s = gl.arange(0, 4, layout=gl.SliceLayout(0, gl.SliceLayout(1, LS3)))
    swid = rs // 32
    start = (((rs % 32) * W + swid) * ((L - 8) // (ROWS - 1))) & ~3
    soff3 = start[:, None, None] + g2[None, :, None] * 4 + c4s[None, None, :]
    sx3 = gl.amd.gfx1250.buffer_load(seg_ptr, soff3)
    sx = gl.convert_layout(gl.reshape(sx3, [ROWS, 8]), LS, assert_trivial=True)
    NSW: gl.constexpr = 32 * 8
    pw = gl.fdiv((K * NSW) + 0.0 * L, L.to(gl.float32))
    vw = pw * (1.0 / W) - pw * gl.fdiv(K + 0.0 * L, L.to(gl.float32)) * (1.0 / W)
    sw = vw * gl.rsqrt(gl.maximum(vw, 1e-12))
    rankw = gl.minimum((pw * (TGT_NUM / 16)).to(gl.int32), (pw + RANK_SIGMAS * sw).to(gl.int32) + 1)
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
    lo = lo + (hi - lo) * gl.fdiv((clo - rankw).to(gl.float32), gl.maximum(clo - chi, 1).to(gl.float32))
    scr.scatter(lo.to(gl.int32, bitcast=True), gl.convert_layout(swid, gl.SliceLayout(1, LS)), 0)
    gl.barrier()
    wt = scr.load(gl.BlockedLayout([W], [32], [W], [0])).to(gl.float32, bitcast=True)
    tmean = gl.sum(wt * (1.0 / W), axis=0)
    gl.store(out_t + row, tmean)

for M, ctx in [(64, 16384), (256, 32768), (512, 65536), (1149, 93500), (512, 248000)]:
    g = torch.Generator(device="cuda").manual_seed(42)
    lg = torch.randn((M, ((ctx+255)//256)*256), device="cuda", generator=g)[:, :ctx]
    ot = torch.empty(M, device="cuda")
    _diag_sample[(M,)](lg, lg.stride(0), ctx, ot, ot, ot, K=2048, TGT_NUM=24, RMIN=32, RANK_SIGMAS=5.0, num_warps=8)
    torch.cuda.synchronize()
    cnts = (lg > ot[:, None]).sum(dim=1)
    n_under = int((cnts < 2048).sum())
    n_ovf504 = int((cnts > 3600).sum())
    print(f"{M:4d}x{ctx:6d}: tmean={ot.mean():.3f} cnt min={int(cnts.min())} med={int(cnts.median())} max={int(cnts.max())} underK={n_under} >3600={n_ovf504}")
