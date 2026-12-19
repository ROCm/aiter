# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Time dense, noncausal BF16 MHA v4 on gfx1201."""

import argparse

import torch

from aiter import logger
from aiter.ops.mha_v4 import AttentionFormat, mha_v4
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.attention.test_mha_v4 import make_inputs


def benchmark(seq, heads, lengths=None):
    def inputs():
        if lengths is None:
            return make_inputs(1, seq, seq, heads, heads)
        return (
            *make_inputs(len(lengths), seq, seq, heads, heads),
            torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        )

    def forward(q, k, v, seqlens_k=None):
        return mha_v4(q, k, v, *([AttentionFormat.BF16] * 3), seqlens_k=seqlens_k)

    bench = RotatingBufferBench()
    names = ["q", "k", "v"]
    if lengths is not None:
        names.append("seqlens_k")
    bench.build_pool([inputs], [names])
    ms = bench.bench(forward, kernels_per_graph=16, num_replays=5)
    logger.info(
        "MHA v4 BF16 S=%d H=%d D=128 seqlens_k=%s time=%.3f ms", seq, heads, lengths, ms
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=int, default=4096)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--seqlens-k", nargs="+", type=int)
    args = parser.parse_args()
    benchmark(args.seq, args.heads, args.seqlens_k)
