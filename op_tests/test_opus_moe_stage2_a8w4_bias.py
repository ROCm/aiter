# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Opus A8W4 MoE stage2 with the per-expert stage2 bias (``bias2``).

A routed row contributes ``(gemm + bias2[expert]) * weight``. The GEMM part of
the reference is the same kid without bias; the bias part is torch.
"""

import argparse
import itertools

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.fused_moe import moe_sorting
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.opus import moe_stage2_a8w4 as opus_a8w4
from aiter.test_common import benchmark, checkAllclose, run_perftest
from csrc.opus_moe.opus_moe_common import (
    opus_a8w4_scale_cols_for_effective_inter_dim,
    opus_a8w4_stage2_instance_from_name,
)

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx950"]

# One kid per epilogue: direct atomic, BF16 route-out, MXFP8 route-out.
DEFAULT_KERNELS = [
    "opus_moe2_afp8_wfp4_atomic_t16x128x256_sbm16_cache_b3_ws2_bt256",
    "opus_moe2_afp8_wfp4_bf16_t64x256x256_sbm64_rbn3072",
    "opus_moe2_afp8_wfp4_fp8_t64x256x256_sbm64_rbn3072",
]

# 2^-6: keeps the GEMM term the size of the bias term, so BF16 rounding of the
# sum cannot hide a missing or misplaced bias.
A_SCALE_E8M0 = 127 - 6
W_SCALE_E8M0 = 127
BIAS_STD = 2.0


def run_torch(out_nobias, bias2, topk_ids, topk_weights):
    # Reference only: add the weighted per-expert bias to the bias-free output.
    bias_term = (topk_weights.unsqueeze(-1) * bias2[topk_ids.long()]).sum(dim=1)
    return out_nobias.to(dtypes.fp32) + bias_term


def _random_fp8(shape):
    # e4m3 bytes with exponent field 1..6: finite, |x| in [2^-6, 1).
    magnitude = torch.randint(0x08, 0x38, shape, dtype=torch.uint8)
    sign = torch.randint(0, 2, shape, dtype=torch.uint8) << 7
    return (magnitude | sign).view(dtypes.fp8)


@benchmark()
def test_opus_stage2_bias(token, model_dim, inter_dim, E, topk, kernel):
    instance = opus_a8w4_stage2_instance_from_name(kernel)
    assert instance is not None, f"unknown Opus A8W4 stage2 kernel {kernel!r}"
    launch = opus_a8w4.stage2_launch_config(instance.kid)

    inter_states = _random_fp8((token, topk, inter_dim))
    w2 = torch.randint(
        0, 256, (E, model_dim, inter_dim // 2), dtype=torch.uint8
    ).view(dtypes.fp4x2)
    bias2 = torch.clamp(
        BIAS_STD * torch.randn((E, model_dim), dtype=dtypes.fp32),
        -2 * BIAS_STD,
        2 * BIAS_STD,
    )
    score = torch.randn((token, E), dtype=dtypes.fp32)
    topk_weights, topk_ids = torch.topk(torch.softmax(score, dim=-1), topk)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    topk_ids = topk_ids.to(dtypes.i32)

    sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, out = moe_sorting(
        topk_ids, topk_weights, E, model_dim, dtypes.bf16, launch.sort_block_m
    )[:5]
    scale_cols = opus_a8w4_scale_cols_for_effective_inter_dim(inter_dim)
    a2_scale = torch.full(
        (sorted_ids.shape[0], scale_cols), A_SCALE_E8M0, dtype=torch.uint8
    ).view(dtypes.fp8_e8m0)
    w2_scale = torch.full(
        (E * model_dim, scale_cols), W_SCALE_E8M0, dtype=torch.uint8
    ).view(dtypes.fp8_e8m0)

    def run(bias):
        # The model hands stage2 the zeroed moe_buf; atomic kids accumulate.
        out.zero_()
        return opus_a8w4.opus_moe_stage2_a8w4_fwd(
            inter_states,
            w2,
            a2_scale,
            w2_scale,
            sorted_ids,
            sorted_weights,
            sorted_expert_ids,
            num_valid_ids,
            launch=launch,
            inter_dim_pad=0,
            out=out,
            token_num=token,
            topk=topk,
            bias2=bias,
        )

    out_nobias = run(None).clone()
    ref = run_torch(out_nobias, bias2, topk_ids, topk_weights)
    # MXFP8 route-out keeps 3 mantissa bits per value.
    atol, rtol = (0.25, 0.1) if launch.route_out_fp8 else (0.05, 0.02)
    # The reference must be told apart from a dropped bias.
    dropped = checkAllclose(
        ref, out_nobias.to(dtypes.fp32), rtol=rtol, atol=atol, printLog=False
    )
    assert dropped > 0.5, f"bias term too small to test: {dropped:.2%} mismatch"

    candidates = {"opus_bias2": lambda: run(bias2)}
    flops = 2 * token * topk * model_dim * inter_dim
    active_experts = min(E, token * topk)
    nbytes = (
        inter_states.numel()
        + active_experts * model_dim * (inter_dim // 2)
        + active_experts * bias2.shape[1] * bias2.element_size()
        + out.numel() * out.element_size()
    )
    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates.items():
        result, us = run_perftest(fn)
        err = checkAllclose(
            ref,
            result.to(dtypes.fp32),
            rtol=rtol,
            atol=atol,
            msg=f"{name}: {kernel}",
        )
        assert err == 0, f"{name}: {err:.2%} of elements outside rtol/atol"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = flops / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err
    return ret


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "Opus A8W4 stage2 unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-t", "--token", type=int, nargs="*", default=[16, 128, 1024], help="tokens"
    )
    parser.add_argument(
        "-dim",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(3072, 3072)],
        help="model_dim,inter_dim, e.g. -dim 3072,3072",
    )
    parser.add_argument(
        "-e", "--expert", type=int, nargs="*", default=[128], help="experts"
    )
    parser.add_argument("-k", "--topk", type=int, nargs="*", default=[4], help="topk")
    parser.add_argument(
        "--kernel",
        type=str,
        nargs="*",
        default=DEFAULT_KERNELS,
        help="Opus A8W4 stage2 kernel names",
    )
    args = parser.parse_args()

    df = []
    for kernel, (model_dim, inter_dim), E, topk, token in itertools.product(
        args.kernel, args.dim, args.expert, args.topk, args.token
    ):
        df.append(test_opus_stage2_bias(token, model_dim, inter_dim, E, topk, kernel))
    df = pd.DataFrame(df)
    aiter.logger.info(
        "opus_moe_stage2_a8w4 bias2 summary (markdown):\n%s",
        df.to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
