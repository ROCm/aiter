# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Time dense and packed BF16 MHA v4 on gfx1201."""

import argparse
import itertools

import torch

from aiter import logger
from aiter.ops.mha_v4 import AttentionFormat, mha_v4
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.attention.test_mha_v4 import make_inputs


def benchmark(
    seq,
    heads,
    lengths=None,
    head_dim=128,
    documents=None,
    causal=False,
    causal_block=1,
    kv_splits=1,
    fp8_v=False,
    int8_qk=False,
    fp8_qk=False,
):
    qk_format = AttentionFormat.INT8 if int8_qk else AttentionFormat.BF16
    if fp8_qk:
        qk_format = AttentionFormat.FP8_E4M3
    v_format = (
        AttentionFormat.FP8_E4M3 if fp8_v or int8_qk or fp8_qk else AttentionFormat.BF16
    )

    def inputs():
        if documents is not None:
            total = sum(documents)
            q, k, v = make_inputs(1, total, total, heads, heads, head_dim)
            cu = torch.tensor(
                [0, *itertools.accumulate(documents)], device="cuda", dtype=torch.int32
            )
            return q[0], k[0], v[0], cu
        if lengths is None:
            return make_inputs(1, seq, seq, heads, heads, head_dim)
        return (
            *make_inputs(len(lengths), seq, seq, heads, heads, head_dim),
            torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        )

    def forward(q, k, v, seqlens_k=None, cu_seqlens=None):
        if documents is not None:
            return mha_v4(
                q,
                k,
                v,
                *([AttentionFormat.BF16] * 3),
                cu_seqlens=cu_seqlens,
                causal=causal,
                kv_splits=kv_splits,
                max_seqlen=max(documents)
            )
        return mha_v4(
            q,
            k,
            v,
            qk_format,
            qk_format,
            v_format,
            seqlens_k=seqlens_k,
            causal=causal,
            kv_splits=kv_splits,
            causal_block=causal_block,
        )

    bench = RotatingBufferBench()
    names = ["q", "k", "v"]
    if documents is not None:
        names.append("cu_seqlens")
    elif lengths is not None:
        names.append("seqlens_k")
    bench.build_pool([inputs], [names])
    ms = bench.bench(forward, kernels_per_graph=16, num_replays=5)
    logger.info(
        "MHA v4 Q/K=%s V=%s S=%d H=%d D=%d seqlens_k=%s documents=%s causal=%s causal_block=%d kv_splits=%s time=%.3f ms",
        qk_format.name,
        v_format.name,
        sum(documents) if documents is not None else seq,
        heads,
        head_dim,
        lengths,
        documents,
        causal,
        causal_block,
        kv_splits,
        ms,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=int, default=4096)
    parser.add_argument("--heads", type=int, default=8)
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--seqlens-k", nargs="+", type=int)
    layout.add_argument(
        "--thd",
        nargs="+",
        type=int,
        help="Packed document lengths (requires --head-dim 256)",
    )
    parser.add_argument("--head-dim", type=int, choices=(128, 256), default=128)
    parser.add_argument(
        "--causal",
        action="store_true",
        help="Use a bottom-right BSHD or per-document THD causal mask",
    )
    parser.add_argument("--causal-block", type=int, default=1)
    parser.add_argument("--kv-splits", default="1", help="Positive split count or auto")
    parser.add_argument(
        "--fp8-v", action="store_true", help="Include per-tensor V quantization"
    )
    qk = parser.add_mutually_exclusive_group()
    qk.add_argument(
        "--fp8-qk",
        action="store_true",
        help="Include per-tensor FP8 Q/K/V quantization",
    )
    qk.add_argument(
        "--int8-qk", action="store_true", help="Include INT8 Q/K and FP8 V quantization"
    )
    args = parser.parse_args()
    if args.fp8_qk and args.head_dim != 128:
        parser.error("--fp8-qk requires D=128")
    if args.int8_qk and args.head_dim != 128:
        parser.error("--int8-qk requires D=128")
    if args.fp8_v and args.head_dim != 128:
        parser.error("--fp8-v requires D=128")
    if args.kv_splits != "auto" and (
        not args.kv_splits.isdecimal() or int(args.kv_splits) < 1
    ):
        parser.error("--kv-splits requires a positive integer or auto")
    if args.causal and args.head_dim != 256:
        parser.error("--causal requires D=256")
    if args.causal_block != 1 and (
        args.causal_block < 1 or not args.causal or args.thd
    ):
        parser.error("--causal-block must be positive and requires causal BSHD")
    if args.thd and (args.head_dim != 256 or min(args.thd) < 0 or max(args.thd) == 0):
        parser.error("--thd requires D=256, nonnegative lengths and at least one token")
    benchmark(
        args.seq,
        args.heads,
        args.seqlens_k,
        args.head_dim,
        args.thd,
        args.causal,
        args.causal_block,
        "auto" if args.kv_splits == "auto" else int(args.kv_splits),
        args.fp8_v,
        args.int8_qk,
        args.fp8_qk,
    )
