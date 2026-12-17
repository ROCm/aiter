"""Measure pipelined FP4 + HS_MMA vs FP4 + HS_VALU vs HYBRID on gfx1250."""

import statistics
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _bench_pipe_kernel(out_ptr, ITERS: gl.constexpr, M_INSTR: gl.constexpr, BM: gl.constexpr, NW: gl.constexpr, MODE: gl.constexpr):
    # MODE: 0=pure_fp4, 1=pipe_hs_mma, 2=pipe_hs_valu, 3=pipe_hybrid_half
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

    a = gl.full([NW, MW, 64], 1, gl.uint8, dot_a)
    b = gl.full([NW, 64, N], 1, gl.uint8, dot_b)
    sa = gl.full([NW, MW, 4], 127, gl.uint8, sc_a)
    sb = gl.full([NW, N, 4], 127, gl.uint8, sc_b)

    hs_l: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3, transposed=False, instr_shape=[16, 16, 32], rank=3,
        warp_bases=wb, reg_bases=[],
    )
    dot_w: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=hs_l, k_width=8)
    dot_p: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=hs_l, k_width=8)

    if MODE == 1:
        w = gl.full([NW, 16, MW], 0.1, gl.float16, dot_w)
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
    elif MODE == 2:
        w_v = gl.full([NW, MW, N], 0.1, gl.float32, mma)
        v_acc = gl.zeros([NW, MW, N], gl.float32, mma)
        s_prev = gl.zeros([NW, MW, N], gl.float32, mma)
        for _ in range(ITERS):
            gl.amd.hint.sched_barrier()
            z = gl.zeros([NW, MW, N], gl.float32, mma)
            s_cur = gl.amd.gfx1250.wmma_scaled(a, sa, "e2m1", b, sb, "e2m1", z)
            r = gl.inline_asm_elementwise(
                asm="v_dual_max_num_f32 $0, 0, $2 :: v_dual_max_num_f32 $1, 0, $3",
                constraints="=v,=v,v,v",
                args=[s_prev], dtype=gl.float32, is_pure=True, pack=2,
            )
            v_acc = gl.fma(r, w_v, v_acc)
            s_prev = s_cur
        out_val = gl.sum(gl.reshape(v_acc, [NW * MW * N]), axis=0) + gl.sum(gl.reshape(s_prev, [NW * MW * N]), axis=0)
    elif MODE == 3:
        # Hybrid: split MW into two halves along dim 1: half on HS_MMA, half on HS_VALU!
        HALF_MW: gl.constexpr = MW // 2
        if M_INSTR == 32:
            rb_h: gl.constexpr = [] if BM == 2 else [[0, 1, 0]]
        else:
            rb_h: gl.constexpr = [[0, 1, 0]] if BM == 2 else [[0, 1, 0], [0, 2, 0]]
        mma_h: gl.constexpr = gl.amd.AMDWMMALayout(
            version=3, transposed=False, instr_shape=[M_INSTR, 16, 128], rank=3,
            warp_bases=wb, reg_bases=rb_h,
        )
        op_h: gl.constexpr = gl.amd.AMDWMMALayout(
            version=3, transposed=False, instr_shape=[M_INSTR, 16, 64], rank=3,
            warp_bases=wb, reg_bases=rb_h,
        )
        da_h: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=op_h, k_width=16)
        db_h: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=op_h, k_width=16)
        sca_h: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(da_h, [NW, HALF_MW, 4])
        scb_h: gl.constexpr = gl.amd.gfx1250.get_wmma_scale_layout(db_h, [NW, N, 4])
        a0 = gl.full([NW, HALF_MW, 64], 1, gl.uint8, da_h)
        a1 = gl.full([NW, HALF_MW, 64], 2, gl.uint8, da_h)
        b_h = gl.full([NW, 64, N], 1, gl.uint8, db_h)
        sa0 = gl.full([NW, HALF_MW, 4], 127, gl.uint8, sca_h)
        sa1 = gl.full([NW, HALF_MW, 4], 127, gl.uint8, sca_h)
        sb_h = gl.full([NW, N, 4], 127, gl.uint8, scb_h)
        w = gl.full([NW, 16, HALF_MW], 0.1, gl.float16, dot_w)
        hs_acc = gl.zeros([NW, 16, N], gl.float32, hs_l)
        w_v = gl.full([NW, HALF_MW, N], 0.1, gl.float32, mma_h)
        v_acc = gl.zeros([NW, HALF_MW, N], gl.float32, mma_h)
        s0_prev = gl.zeros([NW, HALF_MW, N], gl.float32, mma_h)
        s1_prev = gl.zeros([NW, HALF_MW, N], gl.float32, mma_h)
        for _ in range(ITERS):
            gl.amd.hint.sched_barrier()
            z0 = gl.zeros([NW, HALF_MW, N], gl.float32, mma_h)
            z1 = gl.zeros([NW, HALF_MW, N], gl.float32, mma_h)
            s0_cur = gl.amd.gfx1250.wmma_scaled(a0, sa0, "e2m1", b_h, sb_h, "e2m1", z0)
            s1_cur = gl.amd.gfx1250.wmma_scaled(a1, sa1, "e2m1", b_h, sb_h, "e2m1", z1)
            p = gl.minimum(gl.maximum(s0_prev.to(gl.float16), 0.0), 1.0)
            p = gl.convert_layout(p, dot_p)
            hs_acc = gl.amd.gfx1250.wmma(w, p, hs_acc)
            r = gl.inline_asm_elementwise(
                asm="v_dual_max_num_f32 $0, 0, $2 :: v_dual_max_num_f32 $1, 0, $3",
                constraints="=v,=v,v,v",
                args=[s1_prev], dtype=gl.float32, is_pure=True, pack=2,
            )
            v_acc = gl.fma(r, w_v, v_acc)
            s0_prev = s0_cur
            s1_prev = s1_cur
        out_val = (
            gl.sum(gl.reshape(hs_acc, [NW * 16 * N]), axis=0)
            + gl.sum(gl.reshape(v_acc, [NW * HALF_MW * N]), axis=0)
            + gl.sum(gl.reshape(s0_prev, [NW * HALF_MW * N]), axis=0)
            + gl.sum(gl.reshape(s1_prev, [NW * HALF_MW * N]), axis=0)
        )
    else:
        acc = gl.zeros([NW, MW, N], gl.float32, mma)
        for _ in range(ITERS):
            acc = gl.amd.gfx1250.wmma_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
        out_val = gl.sum(gl.reshape(acc, [NW * MW * N]), axis=0)

    if gl.program_id(0) == 0:
        gl.store(out_ptr, out_val)


def run_case(label, M_INSTR, BM, NW, mode, ctas=1024, iters=512):
    out = torch.zeros(1, dtype=torch.float32, device="cuda")
    fn = lambda: _bench_pipe_kernel[(ctas,)](
        out, ITERS=iters, M_INSTR=M_INSTR, BM=BM, NW=NW, MODE=mode, num_warps=NW,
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
    flops = ctas * NW * (BM * 32) * 16 * 128 * 2 * iters
    tf = flops / sec / 1e12
    print(f"{label:48s}: {sec*1e6:7.1f} us | FP4={tf:7.0f} TF ({tf/19700*100:5.1f}% of 19.7 PF)")


def main():
    for M_INSTR in [16, 32]:
        for BM in [2, 4]:
            run_case(f"PIPE_HS_MMA   instr={M_INSTR}x16x128 BM={BM}", M_INSTR, BM, 4, 1)
            run_case(f"PIPE_HS_VALU  instr={M_INSTR}x16x128 BM={BM}", M_INSTR, BM, 4, 2)
            run_case(f"PIPE_HYBRID   instr={M_INSTR}x16x128 BM={BM}", M_INSTR, BM, 4, 3)


if __name__ == "__main__":
    main()
