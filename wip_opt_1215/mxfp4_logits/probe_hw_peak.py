"""Measure exact gfx1250 hardware ceilings for 16x16x128 vs 32x16x128 FP4 WMMA + headsum variants."""

import statistics
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _bench_wmma_kernel(out_ptr, ITERS: gl.constexpr, M_INSTR: gl.constexpr, BM: gl.constexpr, NW: gl.constexpr, WITH_HS_MMA: gl.constexpr, WITH_HS_VALU: gl.constexpr):
    MW: gl.constexpr = BM * 32
    N: gl.constexpr = 16
    if NW == 4:
        wb: gl.constexpr = [[1, 0, 0], [2, 0, 0]]
    else:
        wb: gl.constexpr = [[1, 0, 0], [2, 0, 0], [4, 0, 0]]
    if M_INSTR == 32:
        # MW // 32 tiles along dim 1
        if BM == 1:
            rb: gl.constexpr = []
        elif BM == 2:
            rb: gl.constexpr = [[0, 1, 0]]
        elif BM == 4:
            rb: gl.constexpr = [[0, 1, 0], [0, 2, 0]]
        else:
            rb: gl.constexpr = [[0, 1, 0], [0, 2, 0], [0, 4, 0]]
    else:
        if BM == 1:
            rb: gl.constexpr = [[0, 1, 0]]
        elif BM == 2:
            rb: gl.constexpr = [[0, 1, 0], [0, 2, 0]]
        elif BM == 4:
            rb: gl.constexpr = [[0, 1, 0], [0, 2, 0], [0, 4, 0]]
        else:
            rb: gl.constexpr = [[0, 1, 0], [0, 2, 0], [0, 4, 0], [0, 8, 0]]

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

    if WITH_HS_MMA:
        hs_l: gl.constexpr = gl.amd.AMDWMMALayout(
            version=3, transposed=False, instr_shape=[16, 16, 32], rank=3,
            warp_bases=wb, reg_bases=[],
        )
        dot_w: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=hs_l, k_width=8)
        dot_p: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=hs_l, k_width=8)
        w = gl.full([NW, 16, MW], 0.1, gl.float16, dot_w)
        hs_acc = gl.zeros([NW, 16, N], gl.float32, hs_l)

    acc = gl.zeros([NW, MW, N], gl.float32, mma)
    w_v = gl.full([NW, MW, N], 0.1, gl.float32, mma)
    v_acc = gl.zeros([NW, MW, N], gl.float32, mma)

    for _ in range(ITERS):
        acc = gl.amd.gfx1250.wmma_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
        if WITH_HS_MMA:
            p = gl.minimum(gl.maximum(acc.to(gl.float16), 0.0), 1.0)
            p = gl.convert_layout(p, dot_p)
            hs_acc = gl.amd.gfx1250.wmma(w, p, hs_acc)
        if WITH_HS_VALU:
            r = gl.inline_asm_elementwise(
                asm="v_dual_max_num_f32 $0, 0, $2 :: v_dual_max_num_f32 $1, 0, $3",
                constraints="=v,=v,v,v",
                args=[acc], dtype=gl.float32, is_pure=True, pack=2,
            )
            v_acc = gl.fma(r, w_v, v_acc)

    pid = gl.program_id(0)
    if pid == 0:
        s = gl.sum(gl.reshape(acc, [NW * MW * N]), axis=0)
        if WITH_HS_MMA:
            s = s + gl.sum(gl.reshape(hs_acc, [NW * 16 * N]), axis=0)
        if WITH_HS_VALU:
            s = s + gl.sum(gl.reshape(v_acc, [NW * MW * N]), axis=0)
        gl.store(out_ptr, s)


def run_case(label, M_INSTR, BM, NW, hs_mma, hs_valu, ctas=1024, iters=512):
    out = torch.zeros(1, dtype=torch.float32, device="cuda")
    fn = lambda: _bench_wmma_kernel[(ctas,)](
        out, ITERS=iters, M_INSTR=M_INSTR, BM=BM, NW=NW,
        WITH_HS_MMA=hs_mma, WITH_HS_VALU=hs_valu, num_warps=NW,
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
    # FP4 FLOPs only: ctas * NW * (BM * 32) * 16 * 128 * 2 * iters
    flops = ctas * NW * (BM * 32) * 16 * 128 * 2 * iters
    tf = flops / sec / 1e12
    print(f"{label:45s}: {sec*1e6:7.1f} us | FP4={tf:7.0f} TFLOPS ({tf/19700*100:5.1f}% of 19.7 PF)")


def main():
    for M_INSTR in [16, 32]:
        for BM in [2, 4]:
            run_case(f"PURE_FP4 instr={M_INSTR}x16x128 BM={BM} NW=4", M_INSTR, BM, 4, 0, 0)
    for M_INSTR in [16, 32]:
        for BM in [2, 4]:
            run_case(f"FP4+HS_MMA instr={M_INSTR}x16x128 BM={BM} NW=4", M_INSTR, BM, 4, 1, 0)
    for M_INSTR in [16, 32]:
        for BM in [2, 4]:
            run_case(f"FP4+HS_VALU_DUAL instr={M_INSTR}x16x128 BM={BM} NW=4", M_INSTR, BM, 4, 0, 1)


if __name__ == "__main__":
    main()
