"""单卡小测试：确认 v_mfma_scale_f32_16x16x128_f8f6f4（A=MXFP8, B=MXFP4）的 lane 布局。

已在 MI355X 上验证（naive kernel 依赖它），记 g = l // 16：
  A 操作数（FP8，8 个 i32）：lane l 取 A 第 l % 16 行这 128 个 K 字节里的 [16g, 16g+16) 和 [64+16g, 64+16g+16)
      两段（不是连续 32 字节）；scale_a 是该行第 g 个 32 元素块 [32g, 32g+32) 的 E8M0。
  B 操作数（FP4，4 个 i32）：lane l 取 B 第 l % 16 行的字节 [16g, 16g+16)，即元素 [32g, 32g+32)；scale_b 同为第 g 块。
  结果 C = A @ B^T（16x16）：lane l 的第 i 个值是 C[4g + i][l % 16]。
  反过来把权重（FP4）当 A、激活（FP8）当 B，结果是 W @ X^T：lane l 的 4 个值是输出第 l % 16 行的
  第 4g..4g+3 列（同一行 4 个连续列），naive kernel 用的是这种。
反证：A 按连续 32 字节取时误差 1.1（FAIL）。
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from aiter.ops.flydsl.kernels.mega_moe.mega_moe_fused_gemm import AddrBuffer, load_at, store_at
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from aiter.utility import fp4_utils


def mfma_fp8_fp4(acc, a8, b4, sa, sb):
    atom = fx.make_mma_atom(
        fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, fx.Float8E4M3FN, fx.Float4E2M1FN, opsel_a=0, opsel_b=0))
    af = fx.make_rmem_tensor(8, fx.Int32)
    bf = fx.make_rmem_tensor(4, fx.Int32)
    cf = fx.make_rmem_tensor(4, fx.Float32)
    af.store(a8)
    bf.store(b4)
    cf.store(acc)
    fx.gemm(atom, cf, af, bf, cf, scale_a=sa, scale_b=sb)
    return cf.load()


def mfma_fp4_fp8(acc, w4, x8, sw, sx):
    """权重（FP4）作 A 操作数、激活（FP8）作 B 操作数：结果是 W @ X^T。"""
    atom = fx.make_mma_atom(
        fx.rocdl.cdna4.MFMA_Scale(16, 16, 128, fx.Float4E2M1FN, fx.Float8E4M3FN, opsel_a=0, opsel_b=0))
    wf = fx.make_rmem_tensor(4, fx.Int32)
    xf = fx.make_rmem_tensor(8, fx.Int32)
    cf = fx.make_rmem_tensor(4, fx.Float32)
    wf.store(w4)
    xf.store(x8)
    cf.store(acc)
    fx.gemm(atom, cf, wf, xf, cf, scale_a=sw, scale_b=sx)
    return cf.load()


@flyc.kernel
def mfma_kernel(a: fx.Int64, sa: fx.Int64, b: fx.Int64, sb: fx.Int64, c: fx.Int64):
    lane = fx.thread_idx.x
    row = lane % fx.Int32(16)
    grp = lane // fx.Int32(16)
    a_i32 = AddrBuffer(a)
    b_i32 = AddrBuffer(b)
    # A 一行 128 字节 = 32 个 i32；lane 取第 grp 段 32 字节（i32 下标 row*32 + grp*8）
    a_lo = load_at(a_i32, row * fx.Int32(32) + grp * fx.Int32(4), fx.Int32, 4)
    a_hi = load_at(a_i32, row * fx.Int32(32) + fx.Int32(16) + grp * fx.Int32(4), fx.Int32, 4)
    a8 = fx.Vector.from_elements([a_lo[i] for i in range(4)] + [a_hi[i] for i in range(4)], fx.Int32)
    # B 一行 64 字节 = 16 个 i32；lane 取第 grp 段 16 字节
    b4 = load_at(b_i32, row * fx.Int32(16) + grp * fx.Int32(4), fx.Int32, 4)
    # 每行 4 个 scale 字节正好是一个 i32：取整字再移位，避免逐字节读
    s_a = (load_at(AddrBuffer(sa), row) >> (grp * fx.Int32(8))) & fx.Int32(0xFF)
    s_b = (load_at(AddrBuffer(sb), row) >> (grp * fx.Int32(8))) & fx.Int32(0xFF)
    acc = fx.Vector.filled(4, 0.0, fx.Float32)
    acc = mfma_fp8_fp4(acc, a8, b4, s_a, s_b)
    store_at(acc, AddrBuffer(c), lane * fx.Int32(4))
    acc2 = mfma_fp4_fp8(fx.Vector.filled(4, 0.0, fx.Float32), b4, a8, s_b, s_a)
    store_at(acc2, AddrBuffer(c), fx.Int32(256) + lane * fx.Int32(4))


@flyc.jit
def launch(a: fx.Int64, sa: fx.Int64, b: fx.Int64, sb: fx.Int64, c: fx.Int64, stream: fx.Stream):
    mfma_kernel(a, sa, b, sb, c).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


def main():
    torch.manual_seed(0)
    dev = torch.device("cuda", 0)
    a_f = torch.randn(16, 128, device=dev)
    a8 = a_f.to(torch.float8_e4m3fn)
    import os
    unit = os.environ.get("UNIT_SCALE") == "1"
    sa = torch.full((16, 4), 127, dtype=torch.uint8, device=dev) if unit else torch.randint(120, 134, (16, 4), dtype=torch.uint8, device=dev)
    b_f = torch.randn(16, 128, device=dev)
    b4 = fp4_utils.f32_to_mxfp4(b_f).view(torch.uint8).view(16, 64).contiguous()
    sb = torch.full((16, 4), 127, dtype=torch.uint8, device=dev) if unit else torch.randint(120, 134, (16, 4), dtype=torch.uint8, device=dev)
    c = torch.zeros(2, 64, 4, device=dev)
    stream = fx.Stream(torch.cuda.current_stream().cuda_stream)
    _run_compiled(launch, *(fx.Int64(t.data_ptr()) for t in (a8, sa, b4, sb, c)), stream)
    torch.cuda.synchronize()
    a_deq = a8.float() * fp4_utils.e8m0_to_f32(sa).repeat_interleave(32, dim=1)
    b_deq = fp4_utils.mxfp4_to_f32(b4).view(16, 128) * fp4_utils.e8m0_to_f32(sb).repeat_interleave(32, dim=1)
    ref = a_deq @ b_deq.T
    got = torch.empty(16, 16, device=dev)
    got_t = torch.empty(16, 16, device=dev)
    for lane in range(64):
        for i in range(4):
            got[(lane // 16) * 4 + i][lane % 16] = c[0][lane][i]
            got_t[lane % 16][(lane // 16) * 4 + i] = c[1][lane][i]  # W@X^T 的 lane 持有 out[m][n..n+3]
    for name, g in (("A=FP8 B=FP4 (C[m][n])", got), ("A=FP4 B=FP8 (C^T)", got_t)):
        err = (g - ref).abs().max().item() / ref.abs().max().item()
        print(f"{name}: max rel err = {err:.3e}  ->  {'PASS' if err < 1e-5 else 'FAIL'}")


if __name__ == "__main__":
    main()
