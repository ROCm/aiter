"""Exact cycle cost of FP4 WMMA, FP16 WMMA, v_cvt_pk_f16_f32, v_pk_fma_f32, and unrolled pipelined combinations."""

import statistics
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _bench_unrolled(a_ptr, b_ptr, w_ptr, out_ptr, ITERS: gl.constexpr, MODE: gl.constexpr):
    # BM=4, NW=4, M_INSTR=32, N=16, unrolled 2x so s_prev/s_cur is ZERO-COPY!
    NW: gl.constexpr = 4
    BM: gl.constexpr = 4
    MW: gl.constexpr = 128
    N: gl.constexpr = 16
    wb: gl.constexpr = [[1, 0, 0], [2, 0, 0]]
    rb: gl.constexpr = [[0, 1, 0], [0, 2, 0]]

    mma: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3, transposed=False, instr_shape=[32, 16, 128], rank=3,
        warp_bases=wb, reg_bases=rb,
    )
    op: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3, transposed=False, instr_shape=[32, 16, 64], rank=3,
        warp_bases=wb, reg_bases=rb,
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=op, k_width=16)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=op, k_width=16)
    sc_a: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(dot_a, [NW, MW, 4])
    sc_b: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(dot_b, [NW, N, 4])

    i0 = gl.arange(0, NW, layout=gl.SliceLayout(1, gl.SliceLayout(2, dot_a)))[:, None, None]
    i1 = gl.arange(0, MW, layout=gl.SliceLayout(0, gl.SliceLayout(2, dot_a)))[None, :, None]
    i2 = gl.arange(0, 64, layout=gl.SliceLayout(0, gl.SliceLayout(1, dot_a)))[None, None, :]
    a = gl.load(a_ptr + (i0 * MW + i1) * 64 + i2)

    j0 = gl.arange(0, NW, layout=gl.SliceLayout(1, gl.SliceLayout(2, dot_b)))[:, None, None]
    j1 = gl.arange(0, 64, layout=gl.SliceLayout(0, gl.SliceLayout(2, dot_b)))[None, :, None]
    j2 = gl.arange(0, N, layout=gl.SliceLayout(0, gl.SliceLayout(1, dot_b)))[None, None, :]
    b = gl.load(b_ptr + (j0 * 64 + j1) * N + j2)

    sa = gl.full([NW, MW, 4], 120, gl.uint8, sc_a)
    sb = gl.full([NW, N, 4], 120, gl.uint8, sc_b)

    hs_l: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3, transposed=False, instr_shape=[16, 16, 32], rank=3,
        warp_bases=wb, reg_bases=[],
    )
    dot_w: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=hs_l, k_width=8)
    dot_p: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=hs_l, k_width=8)
    w0 = gl.arange(0, NW, layout=gl.SliceLayout(1, gl.SliceLayout(2, dot_w)))[:, None, None]
    w1 = gl.arange(0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(2, dot_w)))[None, :, None]
    w2 = gl.arange(0, MW, layout=gl.SliceLayout(0, gl.SliceLayout(1, dot_w)))[None, None, :]
    w = gl.load(w_ptr + (w0 * 16 + w1) * MW + w2)

    if MODE == 0:
        # Pure FP4 WMMA (2 steps/iter)
        acc = gl.zeros([NW, MW, N], gl.float32, mma)
        for _ in range(ITERS):
            acc = gl.amd.gfx1250.wmma_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
            acc = gl.amd.gfx1250.wmma_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
        out_val = gl.sum(gl.reshape(acc, [NW * MW * N]), axis=0)
    elif MODE == 1:
        # Pure FP16 WMMA (4 x 16x16x32 per step, 2 steps/iter)
        p = gl.full([NW, MW, N], 0.5, gl.float16, dot_p)
        hs = gl.zeros([NW, 16, N], gl.float32, hs_l)
        for _ in range(ITERS):
            gl.amd.hint.sched_barrier()
            hs = gl.amd.gfx1250.wmma(w, p, hs)
            hs = gl.amd.gfx1250.wmma(w, p, hs)
        out_val = gl.sum(gl.reshape(hs, [NW * 16 * N]), axis=0)
    elif MODE == 2:
        # Unrolled 2x pipelined FP4 + HS_MMA (ZERO reg copies!)
        hs = gl.zeros([NW, 16, N], gl.float32, hs_l)
        s0 = gl.zeros([NW, MW, N], gl.float32, mma)
        s1 = gl.zeros([NW, MW, N], gl.float32, mma)
        for _ in range(ITERS):
            gl.amd.hint.sched_barrier()
            z0 = gl.zeros([NW, MW, N], gl.float32, mma)
            s0 = gl.amd.gfx1250.wmma_scaled(a, sa, "e2m1", b, sb, "e2m1", z0)
            p1 = gl.minimum(gl.maximum(s1.to(gl.float16), 0.0), 1.0)
            p1 = gl.convert_layout(p1, dot_p)
            hs = gl.amd.gfx1250.wmma(w, p1, hs)
            gl.amd.hint.sched_barrier()
            z1 = gl.zeros([NW, MW, N], gl.float32, mma)
            s1 = gl.amd.gfx1250.wmma_scaled(a, sa, "e2m1", b, sb, "e2m1", z1)
            p0 = gl.minimum(gl.maximum(s0.to(gl.float16), 0.0), 1.0)
            p0 = gl.convert_layout(p0, dot_p)
            hs = gl.amd.gfx1250.wmma(w, p0, hs)
        out_val = gl.sum(gl.reshape(hs, [NW * 16 * N]), axis=0) + gl.sum(gl.reshape(s1, [NW * MW * N]), axis=0)
    elif MODE == 3:
        # Unrolled 2x pipelined FP4 + HS_MMA WITHOUT sched_barrier (let LLVM interleave freely!)
        hs = gl.zeros([NW, 16, N], gl.float32, hs_l)
        s0 = gl.zeros([NW, MW, N], gl.float32, mma)
        s1 = gl.zeros([NW, MW, N], gl.float32, mma)
        for _ in range(ITERS):
            z0 = gl.zeros([NW, MW, N], gl.float32, mma)
            s0 = gl.amd.gfx1250.wmma_scaled(a, sa, "e2m1", b, sb, "e2m1", z0)
            p1 = gl.minimum(gl.maximum(s1.to(gl.float16), 0.0), 1.0)
            p1 = gl.convert_layout(p1, dot_p)
            hs = gl.amd.gfx1250.wmma(w, p1, hs)
            z1 = gl.zeros([NW, MW, N], gl.float32, mma)
            s1 = gl.amd.gfx1250.wmma_scaled(a, sa, "e2m1", b, sb, "e2m1", z1)
            p0 = gl.minimum(gl.maximum(s0.to(gl.float16), 0.0), 1.0)
            p0 = gl.convert_layout(p0, dot_p)
            hs = gl.amd.gfx1250.wmma(w, p0, hs)
        out_val = gl.sum(gl.reshape(hs, [NW * 16 * N]), axis=0) + gl.sum(gl.reshape(s1, [NW * MW * N]), axis=0)
    elif MODE == 4:
        # Pure v_cvt_pk_f16_f32 clamp (32 instrs/step, 2 steps/iter)
        s0 = gl.full([NW, MW, N], 0.3, gl.float32, mma)
        acc_f = gl.zeros([NW, MW, N], gl.float16, mma)
        for _ in range(ITERS):
            gl.amd.hint.sched_barrier()
            p0 = gl.minimum(gl.maximum(s0.to(gl.float16), 0.0), 1.0)
            acc_f = acc_f + p0
            p1 = gl.minimum(gl.maximum(s0.to(gl.float16), 0.0), 1.0)
            acc_f = acc_f + p1
        out_val = gl.sum(gl.reshape(acc_f.to(gl.float32), [NW * MW * N]), axis=0)
    else:
        # Unrolled 2x FP4 + FP16 WMMA ONLY (no cvt_pk, to separate matrix cost from cvt cost!)
        p = gl.full([NW, MW, N], 0.5, gl.float16, dot_p)
        hs = gl.zeros([NW, 16, N], gl.float32, hs_l)
        acc = gl.zeros([NW, MW, N], gl.float32, mma)
        for _ in range(ITERS):
            gl.amd.hint.sched_barrier()
            acc = gl.amd.gfx1250.wmma_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
            hs = gl.amd.gfx1250.wmma(w, p, hs)
            acc = gl.amd.gfx1250.wmma_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
            hs = gl.amd.gfx1250.wmma(w, p, hs)
        out_val = gl.sum(gl.reshape(hs, [NW * 16 * N]), axis=0) + gl.sum(gl.reshape(acc, [NW * MW * N]), axis=0)

    if gl.program_id(0) == 0:
        gl.store(out_ptr, out_val)


def main():
    a = torch.randint(0, 256, (4 * 128 * 64,), dtype=torch.uint8, device="cuda")
    b = torch.randint(0, 256, (4 * 64 * 16,), dtype=torch.uint8, device="cuda")
    w = torch.randn((4 * 16 * 128,), dtype=torch.float16, device="cuda")
    out = torch.zeros(1, dtype=torch.float32, device="cuda")
    ctas, iters = 1024, 256  # 2 steps/iter = 512 total steps!
    modes = [
        (0, "PURE_FP4 (4x 32x16x128)"),
        (1, "PURE_FP16 (4x 16x16x32)"),
        (5, "FP4 + FP16_WMMA (no cvt)"),
        (2, "UNROLLED_2X FP4+HS_MMA (sched_bar)"),
        (3, "UNROLLED_2X FP4+HS_MMA (free)"),
        (4, "CVT_PK + ADD_F16"),
    ]
    for mode, label in modes:
        fn = lambda: _bench_unrolled[(ctas,)](a, b, w, out, ITERS=iters, MODE=mode, num_warps=4)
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
        print(f"{label:38s}: {sec*1e6:7.1f} us | equiv FP4={tf:7.0f} TF ({tf/19700*100:5.1f}% of 19.7 PF)")


if __name__ == "__main__":
    main()
