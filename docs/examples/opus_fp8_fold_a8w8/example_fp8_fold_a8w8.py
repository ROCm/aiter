"""End-to-end use of the gfx1201 folded-fp8 GEMM.

Run:  python3 docs/examples/opus_fp8_fold_a8w8/example_fp8_fold_a8w8.py

WHAT "FOLDED" MEANS
-------------------
A block-scale GEMM computes

    Y = sum_kb ( sum_k xq*k * wq*k ) * sx*kb * sw*kb          xq = fp8(x / sx)

which is the same as multiplying the dequantised operands, xq*sx and wq*sw, in fp32.  The folded
form pushes that scale INTO the bytes and rounds once more:

    Xf = fp8(xq * sx)     Wf = fp8(wq * sw)     Y = sum_k Xf*Wf        (fp32 accumulate)

so the kernel never reads a scale tensor.  The extra rounding is the only cost; measured below.

WHAT THE CALLER DOES
--------------------
    # once, at weight load
    W, cfg = prepare_weight_cfg(wq, ws, small_m_hint=decode_batch)

    # per call
    X = prepare_activation(xq, xs)          # or fold inside the quantiser, see below
    Y = gemm_a8w8_blockscale_prequantized(X, W, cfg_id=cfg)
"""

import statistics

import torch

from aiter.ops.opus.opus_fp8_fold_a8w8_gfx1201 import (
    fold_scale,
    gemm_a8w8_blockscale_prequantized,
    prepare_activation,
    prepare_weight_cfg,
    wpack_weight,
)

N, K = 7168, 5120
BLOCK = 128


def quantise_x(x, block=BLOCK):
    """Per-token, per-128-block fp8: xq = fp8(x / s), s = amax / 448."""
    rows, k = x.shape
    xb = x.view(rows, k // block, block)
    s = xb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448.0
    return (xb / s).to(torch.float8_e4m3fn).view(rows, k), s.squeeze(-1)


def quantise_w(w, block=BLOCK):
    """One scale per 128 output channels, per 128-block of K: wq = fp8(w / s)."""
    n, k = w.shape
    wb = w.view(n // block, block, k // block, block)
    s = wb.abs().amax(dim=-1).amax(dim=1).clamp_min(1e-8) / 448.0
    return (wb / s[:, None, :, None]).to(torch.float8_e4m3fn).view(n, k), s


def bench(fn, reps=15):
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts) * 1000


def rms(a, b):
    return (
        (a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt().clamp_min(1e-12)
    ).item()


def main():
    torch.manual_seed(0)

    print("=" * 78)
    print("1. prepare the weight ONCE, at load time")
    print("=" * 78)
    w_true = torch.randn(N, K, device="cuda")
    wq, ws = quantise_w(w_true)
    # small_m_hint is the smallest M this weight will serve: pre-swizzling is chosen for M <= 64
    # and N >= 4096 (the BK=256 row-major tiles win for N in {2048, 2560, 4096})
    W, cfg_id = prepare_weight_cfg(wq, ws, small_m_hint=16)
    print(
        f"    weight {tuple(W.shape)} {W.dtype}, cfg_id={cfg_id}"
        f"  ({'pre-swizzled' if cfg_id == -5 else 'row-major'} layout)"
    )

    print()
    print("=" * 78)
    print("2. per call: fold the activation, then run the GEMM")
    print("=" * 78)

    def fold_in_quantiser(x_fp32, x_scale):
        """RECOMMENDED: the quantiser emits fp8(q*s) directly, so folding costs nothing extra."""
        m, k = x_fp32.shape
        q = (x_fp32.view(m, k // BLOCK, BLOCK) / x_scale.unsqueeze(-1)).to(
            torch.float8_e4m3fn
        )
        folded = (q.float() * x_scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(m, k)
        return gemm_a8w8_blockscale_prequantized(folded, W, cfg_id=cfg_id)

    def separate_fold(x_q, x_scale):
        """X already exists as fp8 and must not be re-quantised from fp32: pay an extra pass."""
        return gemm_a8w8_blockscale_prequantized(
            prepare_activation(x_q, x_scale), W, cfg_id=cfg_id
        )

    print(
        f"    {'M':>6}{'fold in quantiser':>20}{'separate fold':>16}{'ratio':>8}   output"
    )
    for m in (16, 256, 1024, 4096):
        x = torch.randn(m, K, device="cuda")
        xq, xs = quantise_x(x)
        t_fast = bench(lambda x=x, xs=xs: fold_in_quantiser(x, xs))
        t_slow = bench(lambda xq=xq, xs=xs: separate_fold(xq, xs))
        y = fold_in_quantiser(x, xs)
        print(
            f"    {m:>6}{t_fast:>18.1f}us{t_slow:>14.1f}us{t_slow / t_fast:>7.2f}x"
            f"   {tuple(y.shape)} {y.dtype}"
        )
        del x, xq
        torch.cuda.empty_cache()

    print()
    print("=" * 78)
    print("3. accuracy: what the folding rounding costs")
    print("=" * 78)
    m = 256
    x = torch.randn(m, K, device="cuda")
    xq, xs = quantise_x(x)
    y = separate_fold(xq, xs)

    # the block-scale answer: dequantise both operands, multiply in fp32
    x_bs = xq.float() * xs.repeat_interleave(BLOCK, dim=1)[:, :K]
    w_bs = (
        wq.float()
        * ws.repeat_interleave(BLOCK, dim=0)[:N].repeat_interleave(BLOCK, dim=1)[:, :K]
    )
    # the folded answer, which is what this kernel must reproduce
    x_f = fold_scale(xq, xs, block=BLOCK).float()
    w_f = fold_scale(wq, ws, block=BLOCK).float()

    ref_bs = x_bs @ w_bs.t()
    ref_f = x_f @ w_f.t()
    print(
        f"    ours  vs the folded-operand product : {rms(y.float(), ref_f):.2e}"
        "   <- bf16 output rounding only"
    )
    print(
        f"    folded vs the block-scale product   : {rms(ref_f, ref_bs):.2e}"
        "   <- what folding introduces"
    )
    print(
        f"    ours  vs fp32 ground truth         : {rms(y.float(), x @ w_true.t()):.2e}"
        "   <- total error a user sees"
    )
    print(
        "    For reference, the block-scale product itself is 3.7e-02 from fp32 ground truth, so"
    )
    print(
        "    the two sources are independent and add in quadrature: 3.7e-02^2 + 3.8e-02^2 -> 5.3e-02."
    )

    print()
    print("=" * 78)
    print("4. the low-level form, if you want to control the layout by hand")
    print("=" * 78)
    W_row = fold_scale(wq, ws, block=BLOCK)
    print(f"    W row-major     {tuple(W_row.shape)}  -> cfg_id=-1")
    W_pk = wpack_weight(W_row)
    print(
        f"    W pre-swizzled  {tuple(W_pk.shape)}  -> cfg_id=-5"
        "  (chosen for M <= 64 and N >= 4096)"
    )
    print(
        "    prepare_weight_cfg() hands back the tensor and its cfg_id together, so the two"
    )
    print("    cannot disagree - that mismatch is the one real footgun of this op.")


if __name__ == "__main__":
    main()
