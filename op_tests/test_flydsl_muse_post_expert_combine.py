# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse

import pandas as pd
import torch

import aiter
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import benchmark, checkAllclose, run_perftest


def run_torch(slots, scores, weight, eps):
    scaled = (weight * slots).float()
    inv = torch.rsqrt(scaled.square().mean(-1, keepdim=True) + eps)
    return (scores.unsqueeze(-1) * scaled * inv).sum(1).bfloat16()


run_inductor = torch.compile(
    run_torch, fullgraph=True, options={"emulate_precision_casts": True}
)


@benchmark()
def test_muse_post_expert_combine(tokens):
    from aiter.ops.flydsl import flydsl_muse_post_expert_combine

    topk, width = 8, 4096
    device = torch.device("cuda", torch.cuda.current_device())
    slots = torch.randn((tokens, topk, width), dtype=torch.bfloat16, device=device)
    active = torch.rand((tokens, topk, 1), device=device) > 0.35
    slots.mul_(active)
    scores = torch.rand((tokens, topk), device=device)
    scores /= scores.sum(-1, keepdim=True)
    weight = (1 + 0.125 * torch.randn(width, device=device)).bfloat16()
    args = slots, scores, weight, 1e-8
    expected = run_torch(*args)
    magnitude = expected.abs()
    next_value = torch.nextafter(magnitude, torch.full_like(magnitude, float("inf")))
    step = next_value.float() - magnitude.float()
    nbytes = slots.nbytes + scores.nbytes + weight.nbytes + expected.nbytes
    flops = 6 * slots.numel()
    result = {"gfx": get_gfx_runtime()}
    for name, fn in {
        "flydsl": flydsl_muse_post_expert_combine,
        "inductor": run_inductor,
    }.items():
        out, us = run_perftest(fn, *args, use_cuda_event=True)
        actual = out.float()
        err = checkAllclose(expected.float(), actual, rtol=1e-2, atol=1e-2)
        assert err == 0, f"{name} failed the numerical comparison"
        assert ((actual - expected.float()).abs() <= step + 2e-6).all()
        result[f"{name} us"] = us
        result[f"{name} TFLOPS"] = flops / us / 1e6
        result[f"{name} TB/s"] = nbytes / us / 1e6
        result[f"{name} err"] = err
    return result


def test_muse_post_expert_combine_token_counts():
    """Token counts reuse a launcher within each dispatch configuration."""
    from aiter.ops.flydsl import flydsl_muse_post_expert_combine
    from aiter.ops.flydsl.kernels.muse_post_expert_combine import (
        _launch_post_expert_combine,
    )
    from aiter.ops.flydsl.muse_post_expert_combine import _STAGED_MIN_TOKENS

    topk, width = 8, 4096
    device = torch.device("cuda", torch.cuda.current_device())
    weight = (1 + 0.125 * torch.randn(width, device=device)).bfloat16()

    def run(tokens):
        slots = torch.randn((tokens, topk, width), dtype=torch.bfloat16, device=device)
        scores = torch.rand((tokens, topk), device=device)
        scores /= scores.sum(-1, keepdim=True)
        args = slots, scores, weight, 1e-8
        actual = flydsl_muse_post_expert_combine(*args).float()
        error = checkAllclose(run_torch(*args).float(), actual, rtol=1e-2, atol=1e-2)
        assert error == 0, f"{tokens} tokens failed the numerical comparison"
        return len(_launch_post_expert_combine._cf_by_specialization)

    launchers = run(3)
    for tokens in (1, 61, 1027, _STAGED_MIN_TOKENS - 1):
        assert run(tokens) == launchers, f"{tokens} tokens built another launcher"
    large_launchers = run(_STAGED_MIN_TOKENS)
    assert run(_STAGED_MIN_TOKENS + 3) == large_launchers


def main():
    if get_gfx_runtime() not in ("gfx950", "gfx1250"):
        aiter.logger.warning("Muse's expert combine requires gfx950 or gfx1250")
        return
    parser = argparse.ArgumentParser(description="Benchmark Muse's post-expert combine")
    parser.add_argument("-b", "--batch", type=int, nargs="+", default=[64, 16384])
    args = parser.parse_args()
    torch.manual_seed(20261203)
    rows = [test_muse_post_expert_combine(tokens) for tokens in args.batch]
    test_muse_post_expert_combine_token_counts()
    aiter.logger.info(
        "Muse expert combine\n%s", pd.DataFrame(rows).to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
