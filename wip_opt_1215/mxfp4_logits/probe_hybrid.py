"""Verify LLVM auto-VOPD gl.maximum(s, 0.0) and measure 4-MMA vs 3-MMA+1-VALU vs 2-MMA+2-VALU."""

import statistics
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _bench_hybrid(a_ptr, b_ptr, w_ptr, out_ptr, ITERS: gl.constexpr, N_MMA: gl.constexpr):
    # BM=4 rows/warp (128 heads): N_MMA rows use FP16 WMMA, (4 - N_MMA) rows use FP32 VALU (gl.maximum + gl.fma)
    # Use pointer-bumped B load from small ring or XOR in loop so LLVM CANNOT hoist WMMA!
    NW: gl.constexpr = 4
    N: gl.constexpr = 16
    wb: gl.constexpr = [[1, 0, 0], [2, 0, 0]]
    mma1: gl.constexpr = gl.amd.AMDWMMALayout(version=3, transposed=False, instr_shape=[32, 16, 128], rank=3, warp_bases=wb, reg_bases=[])
    op1: gl.constexpr = gl.amd.AMDWMMALayout(version=3, transposed=False, instr_shape=[32, 16, 64], rank=3, warp_bases=wb, reg_bases=[])
    da1: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=op1, k_width=16)
    db1: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=op1, k_width=16)
    sca1: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(da1, [NW, 32, 4])
    scb1: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(db1, [NW, N, 4])
    hs_l: gl.constexpr = gl.amd.AMDWMMALayout(version=3, transposed=False, instr_shape=[16, 16, 32], rank=3, warp_bases=wb, reg_bases=[])
    dot_w: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=hs_l, k_width=8)
    dot_p: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=hs_l, k_width=8)

    # Load 4 individual rows a0..a3 (each [NW, 32, 64]) and b ([NW, 64, 16]) from global
    i0 = gl.arange(0, NW, layout=gl.SliceLayout(1, gl.SliceLayout(2, da1)))[:, None, None]
    i1 = gl.arange(0, 32, layout=gl.SliceLayout(0, gl.SliceLayout(2, da1)))[None, :, None]
    i2 = gl.arange(0, 64, layout=gl.SliceLayout(0, gl.SliceLayout(1, da1)))[None, None, :]
    a0 = gl.load(a_ptr + (i0 * 128 + i1) * 64 + i2)
    a1 = gl.load(a_ptr + (i0 * 128 + 32 + i1) * 64 + i2)
    a2 = gl.load(a_ptr + (i0 * 128 + 64 + i1) * 64 + i2)
    a3 = gl.load(a_ptr + (i0 * 128 + 96 + i1) * 64 + i2)
    sa = gl.full([NW, 32, 4], 120, gl.uint8, sca1)

    j0 = gl.arange(0, NW, layout=gl.SliceLayout(1, gl.SliceLayout(2, db1)))[:, None, None]
    j1 = gl.arange(0, 64, layout=gl.SliceLayout(0, gl.SliceLayout(2, db1)))[None, :, None]
    j2 = gl.arange(0, N, layout=gl.SliceLayout(0, gl.SliceLayout(1, db1)))[None, None, :]
    b = gl.load(b_ptr + (j0 * 64 + j1) * N + j2)
    sb = gl.full([NW, N, 4], 120, gl.uint8, scb1)

    w0 = gl.arange(0, NW, layout=gl.SliceLayout(1, gl.SliceLayout(2, dot_w)))[:, None, None]
    w1 = gl.arange(0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(2, dot_w)))[None, :, None]
    w2 = gl.arange(0, 32, layout=gl.SliceLayout(0, gl.SliceLayout(1, dot_w)))[None, None, :]
    wm0 = gl.load(w_ptr + (w0 * 16 + w1) * 128 + w2)
    wm1 = gl.load(w_ptr + (w0 * 16 + w1) * 128 + 32 + w2)
    wm2 = gl.load(w_ptr + (w0 * 16 + w1) * 128 + 64 + w2)
    wm3 = gl.load(w_ptr + (w0 * 16 + w1) * 128 + 96 + w2)

    wv = gl.full([NW, 32, N], 0.125, gl.float32, mma1)
    hs = gl.zeros([NW, 16, N], gl.float32, hs_l)
    va = gl.zeros([NW, 32, N], gl.float32, mma1)
    s0 = gl.zeros([NW, 32, N], gl.float32, mma1)
    s1 = gl.zeros([NW, 32, N], gl.float32, mma1)
    s2 = gl.zeros([NW, 32, N], gl.float32, mma1)
    s3 = gl.zeros([NW, 32, N], gl.float32, mma1)

    for _ in range(ITERS):
        # 2x unrolled, chaining sb ^= 1 so LLVM cannot hoist ANY wmma!
        gl.amd.hint.sched_barrier()
        sb = sb ^ 1
        t0 = gl.amd.gfx1250.wmma_scaled(a0, sa, "e2m1", b, sb, "e2m1", gl.zeros([NW, 32, N], gl.float32, mma1))
        t1 = gl.amd.gfx1250.wmma_scaled(a1, sa, "e2m1", b, sb, "e2m1", gl.zeros([NW, 32, N], gl.float32, mma1))
        t2 = gl.amd.gfx1250.wmma_scaled(a2, sa, "e2m1", b, sb, "e2m1", gl.zeros([NW, 32, N], gl.float32, mma1))
        t3 = gl.amd.gfx1250.wmma_scaled(a3, sa, "e2m1", b, sb, "e2m1", gl.zeros([NW, 32, N], gl.float32, mma1))
        if N_MMA >= 1:
            hs = gl.amd.gfx1250.wmma(wm0, gl.convert_layout(gl.minimum(gl.maximum(s0.to(gl.float16), 0.0), 1.0), dot_p), hs)
        else:
            va = gl.fma(gl.maximum(s0, 0.0), wv, va)
        if N_MMA >= 2:
            hs = gl.amd.gfx1250.wmma(wm1, gl.convert_layout(gl.minimum(gl.maximum(s1.to(gl.float16), 0.0), 1.0), dot_p), hs)
        else:
            va = gl.fma(gl.maximum(s1, 0.0), wv, va)
        if N_MMA >= 3:
            hs = gl.amd.gfx1250.wmma(wm2, gl.convert_layout(gl.minimum(gl.maximum(s2.to(gl.float16), 0.0), 1.0), dot_p), hs)
        else:
            va = gl.fma(gl.maximum(s2, 0.0), wv, va)
        if N_MMA >= 4:
            hs = gl.amd.gfx1250.wmma(wm3, gl.convert_layout(gl.minimum(gl.maximum(s3.to(gl.float16), 0.0), 1.0), dot_p), hs)
        else:
            va = gl.fma(gl.maximum(s3, 0.0), wv, va)
        gl.amd.hint.sched_barrier()
        sb = sb ^ 1
        s0 = gl.amd.gfx1250.wmma_scaled(a0, sa, "e2m1", b, sb, "e2m1", gl.zeros([NW, 32, N], gl.float32, mma1))
        s1 = gl.amd.gfx1250.wmma_scaled(a1, sa, "e2m1", b, sb, "e2m1", gl.zeros([NW, 32, N], gl.float32, mma1))
        s2 = gl.amd.gfx1250.wmma_scaled(a2, sa, "e2m1", b, sb, "e2m1", gl.zeros([NW, 32, N], gl.float32, mma1))
        s3 = gl.amd.gfx1250.wmma_scaled(a3, sa, "e2m1", b, sb, "e2m1", gl.zeros([NW, 32, N], gl.float32, mma1))
        if N_MMA >= 1:
            hs = gl.amd.gfx1250.wmma(wm0, gl.convert_layout(gl.minimum(gl.maximum(t0.to(gl.float16), 0.0), 1.0), dot_p), hs)
        else:
            va = gl.fma(gl.maximum(t0, 0.0), wv, va)
        if N_MMA >= 2:
            hs = gl.amd.gfx1250.wmma(wm1, gl.convert_layout(gl.minimum(gl.maximum(t1.to(gl.float16), 0.0), 1.0), dot_p), hs)
        else:
            va = gl.fma(gl.maximum(t1, 0.0), wv, va)
        if N_MMA >= 3:
            hs = gl.amd.gfx1250.wmma(wm2, gl.convert_layout(gl.minimum(gl.maximum(t2.to(gl.float16), 0.0), 1.0), dot_p), hs)
        else:
            va = gl.fma(gl.maximum(t2, 0.0), wv, va)
        if N_MMA >= 4:
            hs = gl.amd.gfx1250.wmma(wm3, gl.convert_layout(gl.minimum(gl.maximum(t3.to(gl.float16), 0.0), 1.0), dot_p), hs)
        else:
            va = gl.fma(gl.maximum(t3, 0.0), wv, va)

    out_val = (
        gl.sum(gl.reshape(hs, [NW * 16 * N]), axis=0)
        + gl.sum(gl.reshape(va, [NW * 32 * N]), axis=0)
        + gl.sum(gl.reshape(s0 + s1 + s2 + s3, [NW * 32 * N]), axis=0)
    )
    if gl.program_id(0) == 0:
        gl.store(out_ptr, out_val)


def main():
    a = torch.randint(0, 256, (4 * 128 * 64,), dtype=torch.uint8, device="cuda")
    b = torch.randint(0, 256, (4 * 64 * 16,), dtype=torch.uint8, device="cuda")
    w = torch.randn((4 * 16 * 128,), dtype=torch.float16, device="cuda")
    out = torch.zeros(1, dtype=torch.float32, device="cuda")
    ctas, iters = 1024, 256
    for n_mma in [4, 3, 2, 1, 0]:
        fn = lambda: _bench_hybrid[(ctas,)](a, b, w, out, ITERS=iters, N_MMA=n_mma, num_warps=4)
        fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(10):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            e1.synchronize()
            times.append(e0.elapsed_time(e1) * 1e-3)
        sec = statistics.median(times)
        flops = ctas * 4 * 128 * 16 * 128 * 2 * (iters * 2)
        tf = flops / sec / 1e12
        print(f"HYBRID N_MMA={n_mma} N_VALU={4-n_mma} : {sec*1e6:7.1f} us | FP4={tf:7.0f} TF ({tf/19700*100:5.1f}% of 19.7 PF)")


if __name__ == "__main__":
    main()
