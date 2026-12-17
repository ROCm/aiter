"""Non-folded hardware peak measurement for FP4 WMMA + pipelined headsum on gfx1250."""

import statistics
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _bench_real_kernel(a_ptr, b_ptr, w_ptr, out_ptr, ITERS: gl.constexpr, M_INSTR: gl.constexpr, BM: gl.constexpr, NW: gl.constexpr, MODE: gl.constexpr):
    # MODE: 0=pure_fp4, 1=pipe_hs_mma, 2=pipe_hs_valu_dual
    MW: gl.constexpr = BM * 32
    N: gl.constexpr = 16
    wb: gl.constexpr = [[1, 0, 0], [2, 0, 0]]
    if M_INSTR == 32:
        rb: gl.constexpr = [[0, 1, 0]] if BM == 2 else [[0, 1, 0], [0, 2, 0]]
    else:
        rb: gl.constexpr = [[0, 1, 0], [0, 2, 0]] if BM == 2 else [[0, 1, 0], [0, 2, 0], [0, 4, 0]]

    mma: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3, transposed=False, instr_shape=[M_INSTR, 16, 128], rank=3,
        warp_bases=wb, reg_bases=rb,
    )
    op: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3, transposed=False, instr_shape=[M_INSTR, 16, 64], rank=3,
        warp_bases=wb, reg_bases=rb,
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=op, k_width=16)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=op, k_width=16)
    sc_a: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(dot_a, [NW, MW, 4])
    sc_b: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(dot_b, [NW, N, 4])

    # Load from global so LLVM cannot constant-fold!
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

    if MODE == 0:
        acc = gl.zeros([NW, MW, N], gl.float32, mma)
        for _ in range(ITERS):
            acc = gl.amd.gfx1250.wmma_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
        out_val = gl.sum(gl.reshape(acc, [NW * MW * N]), axis=0)
    elif MODE == 1:
        w0 = gl.arange(0, NW, layout=gl.SliceLayout(1, gl.SliceLayout(2, dot_w)))[:, None, None]
        w1 = gl.arange(0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(2, dot_w)))[None, :, None]
        w2 = gl.arange(0, MW, layout=gl.SliceLayout(0, gl.SliceLayout(1, dot_w)))[None, None, :]
        w = gl.load(w_ptr + (w0 * 16 + w1) * MW + w2)
        hs_acc = gl.zeros([NW, 16, N], gl.float32, hs_l)
        s_prev = gl.zeros([NW, MW, N], gl.float32, mma)
        for _ in range(ITERS):
            gl.amd.hint.sched_barrier()
            z = gl.zeros([NW, MW, N], gl.float32, mma)
            s_cur = gl.amd.gfx1250.wmma_scaled(a, sa, "e2m1", b, sb, "e2m1", z)
            p = gl.minimum(gl.maximum(s_prev.to(gl.float16), 0.0), 1.0)
            p = gl.convert_layout(p, dot_p)
            hs_acc = gl.amd.gfx1250.wmma(w, p, hs_acc)
            s_prev = s_cur
        out_val = gl.sum(gl.reshape(hs_acc, [NW * 16 * N]), axis=0) + gl.sum(gl.reshape(s_prev, [NW * MW * N]), axis=0)
    else:
        w_v = gl.full([NW, MW, N], 0.125, gl.float32, mma)
        v_acc = gl.zeros([NW, MW, N], gl.float32, mma)
        s_prev = gl.zeros([NW, MW, N], gl.float32, mma)
        for _ in range(ITERS):
            gl.amd.hint.sched_barrier()
            z = gl.zeros([NW, MW, N], gl.float32, mma)
            s_cur = gl.amd.gfx1250.wmma_scaled(a, sa, "e2m1", b, sb, "e2m1", z)
            r = gl.maximum(s_prev, 0.0)
            v_acc = gl.fma(r, w_v, v_acc)
            s_prev = s_cur
        out_val = gl.sum(gl.reshape(v_acc, [NW * MW * N]), axis=0) + gl.sum(gl.reshape(s_prev, [NW * MW * N]), axis=0)

    if gl.program_id(0) == 0:
        gl.store(out_ptr, out_val)


def main():
    a = torch.randint(0, 256, (4 * 256 * 64,), dtype=torch.uint8, device="cuda")
    b = torch.randint(0, 256, (4 * 64 * 16,), dtype=torch.uint8, device="cuda")
    w = torch.randn((4 * 16 * 256,), dtype=torch.float16, device="cuda")
    out = torch.zeros(1, dtype=torch.float32, device="cuda")
    ctas, iters = 1024, 512
    for M_INSTR in [16, 32]:
        for BM in [2, 4]:
            for mode, mname in [(0, "PURE_FP4"), (1, "PIPE_HS_MMA"), (2, "PIPE_HS_VALU")]:
                fn = lambda: _bench_real_kernel[(ctas,)](
                    a, b, w, out, ITERS=iters, M_INSTR=M_INSTR, BM=BM, NW=4, MODE=mode, num_warps=4,
                )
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
                flops = ctas * 4 * (BM * 32) * 16 * 128 * 2 * iters
                tf = flops / sec / 1e12
                print(f"{mname:14s} instr={M_INSTR}x16x128 BM={BM} : {sec*1e6:7.1f} us | FP4={tf:7.0f} TF ({tf/19700*100:5.1f}% of 19.7 PF)")


if __name__ == "__main__":
    main()
