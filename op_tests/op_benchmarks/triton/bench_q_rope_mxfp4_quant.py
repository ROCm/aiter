# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from functools import partial

import torch

from aiter import logger
from aiter.ops.triton.rope.q_rope_mxfp4_quant import q_rope_mxfp4_quant
from aiter.ops.triton.utils._triton.arch_info import get_arch
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)


def make_inputs(tokens):
    q = torch.randn(tokens, 32, 128, device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(tokens, 5120, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(32, 5120, device="cuda", dtype=torch.bfloat16) / 64
    positions = torch.arange(tokens, device="cuda")
    angles = torch.randn(tokens, 32, device="cuda", dtype=torch.float32)
    return (
        q,
        hidden,
        weights,
        positions,
        torch.cat((angles.cos(), angles.sin()), dim=-1),
    )


def main():
    if get_arch() != "gfx1250":
        raise RuntimeError("This benchmark measures the gfx1250 projection")
    torch.manual_seed(466)
    tuned = partial(q_rope_mxfp4_quant, weights_dtype=torch.bfloat16)
    baseline = partial(tuned, proj_block_k=256)
    bencher = RotatingBufferBench()
    bencher.min_pool_len = bencher.max_pool_len = 8
    keys = ("q", "hidden", "weights_proj", "positions", "cos_sin_cache")
    for tokens in (8, 16, 32, 64, 96, 128):
        bencher.build_pool([partial(make_inputs, tokens)], [keys])
        base_us = 1000 * bencher.bench(baseline, kernels_per_graph=64)
        tuned_us = 1000 * bencher.bench(tuned, kernels_per_graph=64)
        logger.info("T=%d baseline=%.3f us tuned=%.3f us", tokens, base_us, tuned_us)


if __name__ == "__main__":
    main()
