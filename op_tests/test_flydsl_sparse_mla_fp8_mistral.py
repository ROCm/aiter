# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""fp8 sparse MLA prefill (Mistral-Large-4 TP4: 16 heads, raw fp8 576-byte KV rows, top-k 2048) on gfx950.

Candidates: the FlyDSL kernel (aiter.ops.flydsl.sparse_mla_fp8_prefill_flydsl) and, when SGLang is importable, the
SGLang Triton kernel the server runs today. Inputs follow the server's call: q_nope as the absorb BMM's head-major
view (or contiguous), q_rope a separate buffer, raw fp8 KV rows in a pool, and a padded [T, 1, topk] slot table with
-1 entries (a causal tail, scattered, fully masked rows, a one-key row, a masked middle block); every pool row no
index names is NaN.

Correctness: rel L2 error against an fp32 reference on the same fp8 KV values must stay within 1.05x the Triton
kernel's (1.15x below 32 rows) or 6e-2 without Triton; fully masked rows must be exactly 0; two runs bitwise equal.
"""

import argparse
import itertools

import aiter
import pandas as pd
import torch
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]
H, D_V, D_ROPE = 16, 512, 64
ROW = D_V + D_ROPE


def make_inputs(t, topk, pool, pattern, q_layout, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    kv = (torch.randn(pool, 1, ROW, generator=g, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    q_nope = torch.randn(t, H, D_V, generator=g, device="cuda").to(torch.bfloat16) * 2
    q_rope = torch.randn(t, H, D_ROPE, generator=g, device="cuda").to(torch.bfloat16)
    if q_layout == "head_major":  # the server's view of the absorb BMM output: [H, T, 512] transposed
        q_nope = q_nope.transpose(0, 1).contiguous().transpose(0, 1)
    idx = torch.stack([torch.randperm(pool, generator=g, device="cuda")[:topk] for _ in range(t)]).int()
    pos = torch.arange(topk)[None, :]
    if pattern == "tail":  # the causal rule: row i of a new request has i + 1 keys
        idx = torch.where(pos < (torch.arange(t) % (topk + 37) + 1)[:, None], idx, -1)
    elif pattern == "scatter":
        idx = torch.where(torch.rand(t, topk, generator=g, device="cuda") < 0.3, -1, idx)
    elif pattern == "masked_rows":
        idx[: max(1, t // 3)] = -1
    elif pattern == "one_key":
        idx[:, 1:] = -1
    elif pattern == "mid_gap":
        idx[:, 64:192] = -1
        idx[:, :5] = -1
    # every pool row no index names is NaN, slot 0 included: a kernel reading a row for a -1 key shows it
    used = torch.zeros(pool, dtype=torch.bool)
    used[idx[idx >= 0].long()] = True
    kv.view(torch.uint8).view(pool, ROW)[~used] = 0x7F
    return q_nope, q_rope, kv, idx.unsqueeze(1).contiguous()


@torch.no_grad()
def run_torch(q_nope, q_rope, kv, indices, sm_scale):
    """fp32 reference on the fp8 KV values."""
    kv2 = kv.view(kv.shape[0], ROW).float()
    idx = indices.view(indices.shape[0], -1)
    out = torch.zeros(q_nope.shape[0], H, D_V)
    for r in range(q_nope.shape[0]):
        sel = idx[r][idx[r] >= 0].long()
        if sel.numel() == 0:
            continue
        k = kv2[sel]
        s = q_nope[r].float() @ k[:, :D_V].T + q_rope[r].float() @ k[:, D_V:].T
        out[r] = torch.softmax(s * sm_scale, -1) @ k[:, :D_V]
    return out


def rel_l2(out, ref):
    o, r = out.float().flatten(), ref.float().flatten()
    return ((o - r).norm() / r.norm().clamp_min(1e-30)).item()


@benchmark()
def test_sparse_mla_fp8_prefill(t, topk, pattern, q_layout):
    from aiter.ops.flydsl import sparse_mla_fp8_prefill_flydsl

    sm_scale = 576**-0.5
    q_nope, q_rope, kv, indices = make_inputs(t, topk, max(3 * topk, 4 * t), pattern, q_layout)
    ref = run_torch(q_nope, q_rope, kv, indices, sm_scale)
    candidates = {"flydsl": lambda: sparse_mla_fp8_prefill_flydsl(q_nope, q_rope, kv, indices, sm_scale)}
    try:
        from sglang.kernels.ops.attention.dsa.triton_sparse_mla import triton_sparse_mla_fwd

        candidates = {
            "triton": lambda: triton_sparse_mla_fwd(
                q_nope=q_nope, q_rope=q_rope, kv=kv, indices=indices, sm_scale=sm_scale, d_v=D_V,
                topk_length=None, max_topk_length=topk,
            ).squeeze(0),
            **candidates,
        }
    except ImportError:
        pass

    valid = (indices >= 0).sum().item()
    flops = 2 * valid * H * (ROW + D_V)
    nbytes = valid * ROW + t * H * (ROW * 2 + D_V * 2) + indices.numel() * 4
    ret = {"gfx": get_gfx_runtime()}
    errs = {}
    for name, fn in candidates.items():
        out, us = run_perftest(fn)
        errs[name] = rel_l2(out, ref)
        # elementwise view for the log; the gate is the rel L2 rule below
        checkAllclose(ref, out.float(), rtol=5e-2, atol=5e-2, tol_err_ratio=0.05, msg=f"{name}: sparse MLA fp8")
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} relL2"] = errs[name]
    out = candidates["flydsl"]()
    assert torch.equal(out, candidates["flydsl"]()), "flydsl: not deterministic"
    empty = (indices.view(t, -1) < 0).all(1)
    assert bool((out[empty] == 0).all()), "flydsl: a fully masked row is not 0"
    assert torch.isfinite(out.float()).all(), "flydsl: non-finite output"
    bar = (1.05 if t >= 32 else 1.15) * errs["triton"] if "triton" in errs else 6e-2
    assert errs["flydsl"] <= max(bar, 1e-3), f"flydsl rel L2 {errs['flydsl']:.3e} > {bar:.3e}"
    return ret


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning("sparse_mla_fp8_prefill_flydsl unsupported on %s; skipping", get_gfx_runtime())
        return
    parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter, description=__doc__)
    parser.add_argument("-t", "--tokens", type=int, nargs="*", default=[1, 7, 257, 1031])
    parser.add_argument("-k", "--topk", type=int, nargs="*", default=[2048, 256])
    parser.add_argument("-p", "--pattern", nargs="*",
                        default=["none", "tail", "scatter", "masked_rows", "one_key", "mid_gap"])
    parser.add_argument("-l", "--q_layout", nargs="*", default=["head_major", "contiguous"])
    args = parser.parse_args()
    df = []
    for t, topk, pattern, q_layout in itertools.product(args.tokens, args.topk, args.pattern, args.q_layout):
        df.append(test_sparse_mla_fp8_prefill(t, topk, pattern, q_layout))
    df = pd.DataFrame(df)
    aiter.logger.info("sparse_mla_fp8_prefill_flydsl summary (markdown):\n%s", df.to_markdown(index=False))


if __name__ == "__main__":
    main()
