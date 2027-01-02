# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""flydsl_fused_moe_onestage (bf16 / MXFP8 / MXFP6 experts) against an fp32 torch MoE.

The reference applies the gpt-oss clamped SwiGLU and, for the MX formats, rounds x, both weights (along each GEMM's
K) and the SwiGLU output (along I) through the format: blocks of 32, E8M0 scale 2^ceil(log2(amax / max)),
round-half-even onto the element grid, clamp. Rows get different magnitudes (so a scale applied to the wrong row
or block shows), the gate is scaled past the SwiGLU limit (so the clamp is exercised), and the output buffer is
filled with NaN (so unwritten rows show).
"""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.fused_moe_onestage import (
    flydsl_fused_moe_onestage,
    prepare_fused_moe_onestage_weights,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = [
    "gfx950"
]  # scaled MFMA (MX formats) and the tuned bf16 config are gfx950 only
D = 256
SWIGLU_LIMIT = 7.0
# element grid of each MX format: (smallest normal exponent, mantissa bits, largest value)
MX_GRID = {"mxfp8": (-6, 3, 448.0), "mxfp6": (0, 3, 7.5)}


def fake_mx(x: torch.Tensor, fmt: str) -> torch.Tensor:
    """x rounded through an MX format along its last dim (blocks of 32), returned in fp32."""
    if fmt == "bf16":
        return x.float()
    emin, mbits, vmax = MX_GRID[fmt]
    shape = x.shape
    v = x.float().reshape(-1, 32)
    amax = v.abs().amax(1, keepdim=True)
    scale = torch.exp2(torch.ceil(torch.log2(amax.clamp_min(1e-30) / vmax)))
    scale = torch.where(amax == 0, torch.ones_like(scale), scale)
    y = v / scale
    a = y.abs()
    e = torch.floor(torch.log2(a.clamp_min(2.0**emin))).clamp_min(emin)
    step = torch.exp2(e - mbits)
    q = (torch.round(a / step) * step).clamp_max(vmax)  # torch.round is round-half-even
    return (torch.sign(y) * q * scale).reshape(shape)


def swiglu(g, u, limit=SWIGLU_LIMIT):
    """gpt-oss clamped SwiGLU (aiter ActivationType.Swiglu)."""
    g = g.clamp(max=limit)
    u = u.clamp(-limit, limit)
    return g * torch.sigmoid(1.702 * g) * (u + 1.0)


def run_torch(x, w1, w2, topk_weight, topk_ids, fmt, limit=SWIGLU_LIMIT):
    """fp32 reference: x [T, D], w1 [E, 2I, D] (gate rows first), w2 [E, D, I]; routes outside [0, E) dropped."""
    E, two_i, _ = w1.shape
    inter = two_i // 2
    xq = fake_mx(x, fmt)
    w1q = fake_mx(w1, fmt)
    w2q = fake_mx(w2, fmt)
    T, K = topk_ids.shape
    out = torch.zeros(T, x.shape[1])
    flat = topk_ids.reshape(-1).long()
    rows = torch.arange(T).repeat_interleave(K)
    wts = topk_weight.reshape(-1).float()
    for e in torch.unique(flat).tolist():
        if not 0 <= e < E:
            continue
        sel = (flat == e).nonzero().squeeze(1)
        r = rows[sel]
        gu = xq[r] @ w1q[e].T
        h = fake_mx(swiglu(gu[:, :inter], gu[:, inter:], limit), fmt)
        out.index_add_(0, r, (h @ w2q[e].T) * wts[sel, None])
    return out


def check_close(got, ref, fmt):
    """Per-row-scaled elementwise bound plus a relative L2 bound; returns (err ratio, rel)."""
    # bf16 output after fp32 accumulation, plus MX rounding ties the reference and the kernel may break apart;
    # the per-element bound is scaled by each row's own magnitude, not the batch maximum
    row_scale = ref.abs().amax(1, keepdim=True).clamp_min(1e-6)
    err = checkAllclose(
        (ref / row_scale),
        (got.float() / row_scale),
        rtol=2e-2,
        atol=2e-2 if fmt == "bf16" else 6e-2,
        tol_err_ratio=1e-3,
        msg=f"fused_moe_onestage {fmt}",
    )
    assert err <= 1e-3, f"{fmt}: {err:.3%} of elements outside tolerance"
    assert torch.isfinite(got).all(), f"{fmt}: unwritten or non-finite output"
    rel = ((got.float() - ref).norm() / ref.norm()).item()
    assert rel < (
        5e-3 if fmt == "bf16" else 1e-2
    ), f"{fmt}: relative L2 error {rel:.4f}"
    return err, rel


def make_inputs(tokens, experts, inter, topk, seed=0, dim=D):
    g = torch.Generator(device="cuda").manual_seed(seed)
    D = dim
    # per-row magnitudes over three decades: wrong-row or wrong-block scales show
    x = (
        torch.randn(tokens, D, generator=g)
        * torch.exp2(torch.randint(-4, 6, (tokens, 1), generator=g))
    ).bfloat16()
    w1 = torch.randn(experts, 2 * inter, D, generator=g) * D**-0.5
    w1[:, :inter] *= 4.0  # gate past the SwiGLU limit for part of the rows
    w2 = torch.randn(experts, D, inter, generator=g) * inter**-0.5
    ids = (
        torch.rand(tokens, experts, generator=g)
        .topk(topk, dim=1)
        .indices.to(torch.int32)
    )
    w = torch.rand(tokens, topk, generator=g)
    return (
        x,
        w1.bfloat16().float(),
        w2.bfloat16().float(),
        w / w.sum(1, keepdim=True),
        ids,
    )


@benchmark()
def test_fused_moe_onestage(tokens, experts, inter, topk, fmt, dim=D):
    D = dim
    x, w1, w2, topk_weight, topk_ids = make_inputs(tokens, experts, inter, topk, dim=D)
    ref = run_torch(x, w1, w2, topk_weight, topk_ids, fmt)
    weights = prepare_fused_moe_onestage_weights(w1, w2, fmt=fmt)
    out = torch.full((tokens, D), float("nan"), dtype=torch.bfloat16)

    def run():
        return flydsl_fused_moe_onestage(
            x, weights, topk_weight, topk_ids, swiglu_limit=SWIGLU_LIMIT, out=out
        )

    got, us = run_perftest(run)
    err, rel = check_close(got, ref, fmt)

    routes = tokens * topk
    flops = 2 * routes * (D * 2 * inter + inter * D)
    wbytes = {"bf16": 2, "mxfp8": 1 + 1 / 32, "mxfp6": 0.75 + 1 / 32}[fmt]
    nbytes = experts * 3 * inter * D * wbytes + 2 * tokens * D * 2
    return {
        "gfx": get_gfx_runtime(),
        "us": us,
        "TFLOPS": flops / us / 1e6,
        "TB/s": nbytes / us / 1e6,
        "err": err,
        "rel": rel,
    }


def test_edge_cases(fmt, dim=D):
    """The paths the sweep does not take: more than 1024 experts (aiter moe_sorting), out=None, a non-default
    SwiGLU limit, expert ids outside [0, E) (dropped), no tokens, and the shapes the op refuses.
    """
    D = dim
    tokens, experts, inter, topk, limit = 257, 1025, 128 if D == 256 else 256, 4, 5.0
    x, w1, w2, topk_weight, topk_ids = make_inputs(
        tokens, experts, inter, topk, seed=1, dim=D
    )
    topk_ids[::7, 0] = -1
    topk_ids[3::11, 1] = experts
    weights = prepare_fused_moe_onestage_weights(w1, w2, fmt=fmt)
    got = flydsl_fused_moe_onestage(
        x, weights, topk_weight, topk_ids, swiglu_limit=limit
    )
    check_close(got, run_torch(x, w1, w2, topk_weight, topk_ids, fmt, limit), fmt)

    empty = flydsl_fused_moe_onestage(x[:0], weights, topk_weight[:0], topk_ids[:0])
    assert empty.shape == (0, D)

    def refused(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("expected ValueError")

    refused(
        lambda: flydsl_fused_moe_onestage(
            x, weights, topk_weight[:, :0], topk_ids[:, :0]
        )
    )
    wide = torch.zeros(tokens, 65, dtype=torch.int32)
    refused(lambda: flydsl_fused_moe_onestage(x, weights, wide.float(), wide))
    refused(lambda: flydsl_fused_moe_onestage(x.cpu(), weights, topk_weight, topk_ids))
    refused(lambda: prepare_fused_moe_onestage_weights(w1[:0], w2[:0], fmt=fmt))
    refused(
        lambda: prepare_fused_moe_onestage_weights(w1[:, :128], w2[:, :, :64], fmt=fmt)
    )
    # D 512 runs its own kernels only for the inter dims they support (supports()); the rest take the
    # general kernels, with their own weight layout
    fallback = {"bf16": 384, "mxfp8": 3072}.get(fmt) if D == 512 else None
    if fallback:
        x, w1, w2, topk_weight, topk_ids = make_inputs(
            64, 8, fallback, 2, seed=2, dim=D
        )
        weights = prepare_fused_moe_onestage_weights(w1, w2, fmt=fmt)
        got = flydsl_fused_moe_onestage(x, weights, topk_weight, topk_ids)
        check_close(got, run_torch(x, w1, w2, topk_weight, topk_ids, fmt), fmt)
    aiter.logger.info("fused_moe_onestage %s D %d: edge cases pass", fmt, D)


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "fused_moe_onestage unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    parser = argparse.ArgumentParser(description="flydsl_fused_moe_onestage vs torch")
    parser.add_argument("-f", "--fmt", nargs="*", default=["bf16", "mxfp8", "mxfp6"])
    parser.add_argument(
        "-t",
        "--tokens",
        type=int,
        nargs="*",
        default=[17, 4096, 173520],
        help="173520: a large expert-parallel call (D 256, I 1280, 768 experts, top-6)",
    )
    parser.add_argument(
        "-e",
        "--experts",
        type=int,
        nargs="*",
        default=[96, 192, 768],
        help="96 / 192: expert counts that are not a multiple of the routing sort's 256 threads",
    )
    parser.add_argument("-i", "--inter", type=int, nargs="*", default=[1280])
    parser.add_argument("-k", "--topk", type=int, nargs="*", default=[6])
    parser.add_argument(
        "-d",
        "--dim",
        type=int,
        nargs="*",
        default=[256],
        help="model dim; 512: MAGI-2's 16-head MoE, e.g. -d 512 -e 512 -i 2048 -k 8 -t 188000",
    )
    parser.add_argument(
        "--no-edge", action="store_true", help="skip the edge-case checks"
    )
    args = parser.parse_args()
    for fmt, d in itertools.product(args.fmt, args.dim):
        if not args.no_edge:
            test_edge_cases(fmt, d)
        rows = [
            test_fused_moe_onestage(t, e, i, k, fmt, d)
            for t, e, i, k in itertools.product(
                args.tokens, args.experts, args.inter, args.topk
            )
        ]
        aiter.logger.info(
            "fused_moe_onestage %s D %d:\n%s",
            fmt,
            d,
            pd.DataFrame(rows).to_markdown(index=False),
        )


if __name__ == "__main__":
    main()
