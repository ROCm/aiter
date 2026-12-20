# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""fmoe_fp8_blockscale_g1u1 with bf16 input on gfx942: the a16 kernel quantizes x per 128
values itself. Checks fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x128_pf3, which the
heuristic picks for up to 512 tokens on MI308X, against a torch reference."""

import torch
import torch.nn.functional as F

import aiter
from aiter.fused_moe import moe_sorting
from aiter.jit.utils.chip_info import get_gfx
from aiter.ops.enum import ActivationType
from aiter.ops.shuffle import shuffle_weight

FP8, BLK, BM = torch.float8_e4m3fnuz, 128, 16
KERNEL = "_ZN5aiter55fmoe_bf16_a16_blockscaleFp8_g1u1_vs_silu_1tg_16x128_pf3E"
SHAPES = [(4096, 384, 128, 8, 512), (7168, 128, 256, 8, 512), (7168, 128, 256, 8, 64)]


def quant(x):
    """fp8 per 128 values of the last dim, dequantized."""
    b = x.float().unflatten(-1, (-1, BLK))
    s = b.abs().amax(-1, keepdim=True) / torch.finfo(FP8).max
    return ((b / s).to(FP8).float() * s).flatten(-2)


def block_quant(w):
    """[e, n, k] per 128x128 block: fp8 weights, scales [e, n/128 * k/128], dequantized."""
    e, n, k = w.shape
    b = w.view(e, n // BLK, BLK, k // BLK, BLK).transpose(2, 3)
    s = b.abs().amax((-1, -2), keepdim=True) / torch.finfo(FP8).max
    q = (b / s).to(FP8)
    back = lambda t: t.transpose(2, 3).reshape(e, n, k)
    return back(q), s.view(e, -1), back(q.float() * s)


def run(dim, inter, experts, topk, tokens):
    x = torch.randn(tokens, dim, device="cuda").to(torch.bfloat16)
    w1, w1s, w1d = block_quant(torch.randn(experts, 2 * inter, dim, device="cuda") / 10)
    w2, w2s, w2d = block_quant(torch.randn(experts, dim, inter, device="cuda") / 10)
    tw, ti = torch.topk(torch.randn(tokens, experts, device="cuda").softmax(-1), topk, -1)
    tw, ti = (tw / tw.sum(-1, keepdim=True)).float(), ti.to(torch.int32)
    sids, sw, seid, nvalid, out = moe_sorting(ti, tw, experts, dim, torch.bfloat16, block_size=BM)
    out.zero_()
    aiter.fmoe_fp8_blockscale_g1u1(
        out, x, shuffle_weight(w1, (16, 16)), shuffle_weight(w2, (16, 16)), sids, sw, seid,
        nvalid, topk, torch.empty(0, device="cuda"), w1s, w2s, KERNEL, BLK, BLK, None,
        ActivationType.Silu.value, BM,
    )
    xq, ref = quant(x), torch.zeros(tokens, dim, device="cuda")
    for e in range(experts):
        t, k = (ti == e).nonzero(as_tuple=True)
        if len(t):
            g, u = (xq[t] @ w1d[e].t()).split(inter, -1)
            ref.index_add_(0, t, quant(F.silu(g) * u) @ w2d[e].t() * tw[t, k, None])
    o = out.float()
    nan_rows = int(o.isnan().any(1).sum())
    err = float((o - ref).norm() / ref.norm())
    print(f"dim {dim} inter {inter} experts {experts} topk {topk} tokens {tokens}: "
          f"NaN rows {nan_rows} of {tokens}, relative L2 error {err:.4f}")
    return nan_rows == 0 and err < 0.05


def main():
    if get_gfx() != "gfx942":
        aiter.logger.warning("%s is a gfx942 kernel, skipping on %s", KERNEL, get_gfx())
        return
    torch.manual_seed(0)
    results = [run(*s) for s in SHAPES]
    assert all(results), "fmoe_fp8_blockscale_g1u1 bf16 input: NaN or relative L2 error >= 0.05"


if __name__ == "__main__":
    main()
