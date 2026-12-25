"""moe_a4w4_forward against forward_routed_a4w4 (every output value equal), eagerly and in a CUDA graph
replayed with new inputs, on weight views built the way vLLM builds them from the FlyDSL-layout weights,
with GEMM1's dynamic tail on (default) and off; plus the cosine similarity against the a8w4 chain (FP8
activations) on the same weights.
"""

import argparse

import torch

from aiter.ops.flydsl.moe_a4w4_gfx1250 import moe_a4w4_forward, moe_a4w4_router_errors
from aiter.ops.triton._gluon_kernels.gfx1250.moe.a4w4_prefill.moe_a4w4_fast import (
    forward_routed_a4w4,
)
from aiter.ops.triton.utils.shuffle import moe_weight_decode_view

E, D, N13 = 896, 3584, 1536
M_LIST = (1, 8, 96, 240, 256, 257, 768, 769, 1707, 2048, 2049, 7147, 7770, 8192)


def vllm_views(w13, w13_scale, w2, w2_scale):
    # the dict of vLLM's AiterGluonMxfp4ExpertsMonolithic.process_weights_after_loading
    return {
        "w13": moe_weight_decode_view(w13),
        "w13_scale": w13_scale.view(torch.uint8).transpose(-1, -2),
        "w2": moe_weight_decode_view(w2),
        "w2_scale": w2_scale.view(torch.uint8).transpose(-1, -2),
    }


def make_weights(dev, seed=1):
    # FlyDSL-layout parameters: w13 [E, 2I, D/2], w13 scales [E, 2I/32, D], w2 [E, D, I/2], w2 scales [E, D/32, I]
    g = torch.Generator(device=dev).manual_seed(seed)

    def r(*s):
        return torch.randint(0, 256, s, dtype=torch.uint8, device=dev, generator=g)

    def sc(*s):
        return torch.randint(119, 123, s, dtype=torch.uint8, device=dev, generator=g)

    return vllm_views(
        r(E, N13, D // 2),
        sc(E, N13 // 32, D),
        r(E, D, N13 // 4),
        sc(E, D // 32, N13 // 2),
    )


def make_inputs(M, seed, dev, skew=1.0, dtype=torch.float32, bias=True):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = (torch.randn(M, D, device=dev, generator=g) * 0.2).to(torch.bfloat16)
    pop = torch.randn(E, device=dev, generator=g).sort(descending=True).values
    lg = (torch.randn(M, E, device=dev, generator=g) + skew * pop).to(dtype)
    b = torch.randn(E, device=dev, generator=g) * 0.1 if bias else None
    return x, lg, b


def differing(a, b):
    return int((a.view(torch.int16) != b.view(torch.int16)).sum())


def check_eager(M, W, dev, fwd=None, **kw):
    x, lg, b = make_inputs(M, M, dev, **kw)
    ref = forward_routed_a4w4(x, lg, b, W)
    out = moe_a4w4_forward(x, lg, W, top_k=16, e_score_correction_bias=b, **(fwd or {}))
    torch.cuda.synchronize()
    d = differing(out, ref)
    e = moe_a4w4_router_errors(dev)
    print(
        f"M {M} {kw or ''} {fwd or ''} eager: {d} of {out.numel()} values differ, "
        f"{e} router timeouts",
        flush=True,
    )
    return d == 0 and e == 0


def check_graph(M, W, dev, replays=3):
    x, lg, b = make_inputs(M, M + 1, dev)
    moe_a4w4_forward(x, lg, W, top_k=16, e_score_correction_bias=b)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = moe_a4w4_forward(x, lg, W, top_k=16, e_score_correction_bias=b)
    ok = True
    for i in range(replays):
        x1, lg1, b1 = make_inputs(M, 1000 + 7 * M + i, dev, skew=0.5 * i)
        x.copy_(x1)
        lg.copy_(lg1)
        b.copy_(b1)
        g.replay()
        ref = forward_routed_a4w4(x, lg, b, W)
        torch.cuda.synchronize()
        d = differing(out, ref)
        e = moe_a4w4_router_errors(dev)
        print(
            f"M {M} graph replay {i}: {d} of {out.numel()} values differ, {e} router timeouts",
            flush=True,
        )
        ok &= d == 0 and e == 0
    del g
    return ok


def check_a8w4(M, W, dev):
    try:
        from aiter.ops.triton.moe.moe_op_gemm_a8w4 import moe_a8w4_forward
    except ImportError:
        print("moe_a8w4_forward is not in this tree: a8w4 comparison skipped")
        return True

    x, lg, b = make_inputs(M, 77 + M, dev)
    o4 = moe_a4w4_forward(x, lg, W, top_k=16, e_score_correction_bias=b).float()
    o8 = moe_a8w4_forward(x, lg, W, top_k=16, e_score_correction_bias=b).float()
    cos = torch.nn.functional.cosine_similarity(o4, o8, dim=1)
    ratio = o4.norm(dim=1) / o8.norm(dim=1)
    print(
        f"M {M} a4w4 vs a8w4: row cosine min {cos.min():.4f} mean {cos.mean():.4f}; "
        f"norm ratio median {ratio.median():.4f} min {ratio.min():.4f} max {ratio.max():.4f}",
        flush=True,
    )
    # FP4 against FP8 rounding alone gives a mean cosine of about 0.974 on random data
    return bool(cos.mean() > 0.96) and bool((ratio - 1).abs().max() < 0.05)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", type=int, nargs="*", default=list(M_LIST))
    p.add_argument("--a8w4", type=int, nargs="*", default=[96, 7147])
    p.add_argument(
        "--no-extras",
        action="store_true",
        help="skip the bf16-logits and no-bias checks",
    )
    a = p.parse_args()
    dev = torch.device("cuda")
    W = make_weights(dev)
    ok = True
    for M in a.m:
        ok &= check_eager(M, W, dev)
        ok &= check_graph(M, W, dev)
    for M in () if a.no_extras else (8, 2049, 7770):
        ok &= check_eager(M, W, dev, dtype=torch.bfloat16)
    for M in () if a.no_extras else (96, 7147):
        ok &= check_eager(M, W, dev, bias=False)
    for M in () if a.no_extras else (2049, 7770):
        ok &= check_eager(M, W, dev, fwd={"dyn_tail": False})
    for M in a.a8w4:
        ok &= check_a8w4(M, W, dev)
    print("ALL OK" if ok else "FAILURES", flush=True)
    assert ok


if __name__ == "__main__":
    main()
