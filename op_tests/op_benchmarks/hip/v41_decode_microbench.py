#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Decode-step microbench for the DeepSeek-V4.1-Flash indexer.

The FP8 indexer is replicated, so every rank scores the full key set. Decode
concurrency is the query batch: one new token per sequence, speculative
decoding off. Context is the bench's 100k-token decode.

Time deepgemm_fp8_paged_mqa_logits and top_k_per_row_decode separately
and together. No checkpoint required.

--index-cache empty (the default) zeroes the cache so that all scores tie.
Use --index-cache random for realistic logits: it fills the cache with FP8 keys
and positive scales, so the logits are real relu-weighted scores.
--topk ballot swaps top_k_per_row_decode for the ballot top-k in
csrc/kernels/topk_ballot_kernels.cu, which returns the same indices; it splits
a long row over several workgroups when that is faster.

    python op_tests/op_benchmarks/hip/v41_decode_microbench.py --topk ballot --index-cache random
"""

import argparse

import torch

from aiter import dtypes
from aiter.ops.triton.attention.pa_mqa_logits import deepgemm_fp8_paged_mqa_logits

if __package__:
    from .bench_topk_ballot import K, Split, aiter_call, build_so, check_ballot_arch
else:
    from bench_topk_ballot import K, Split, aiter_call, build_so, check_ballot_arch

DEVICE = "cuda"
INDEX_HEADS = 32
INDEX_DIM = 128
INDEX_BLOCK = 16  # MQA_LOGITS_PRESHUFFLE_ROWS

# 100k-token decode. visible keys = (position + 1) // ratio.
# Indexer runs on 8 layers: three ratio-2 owners, the ratio-1 candidate
# producer, and four candidate consumers (2048 blocks * 8 rows).
INDEX_CASES = (
    ("indexer ratio2 50k", 50_000, 3),
    ("indexer ratio1 100k", 100_000, 1),
    ("indexer candidates 16k", 16_384, 4),
)
CONCURRENCY = (1, 4, 8)


def _events(fn, iters):
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters * 1000.0  # microseconds


def bench(fn, warmup=5, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    graph_us = None
    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        torch.cuda.synchronize()
        graph_us = _events(graph.replay, iters)
    # Graph capture is what the server uses; keep the eager time if it refuses.
    except Exception as exc:  # noqa: BLE001 -- any refusal, reported in the table
        graph_us = f"capture failed: {type(exc).__name__}: {exc}"
    eager_us = _events(fn, iters)
    return eager_us, graph_us


def make_indexer(batch, n_keys, index_cache, topk):
    assert n_keys % INDEX_BLOCK == 0
    # The preshuffle logits kernel prefetches past the last live block. A table
    # sized exactly to the context faults; the real block table is wider than
    # the live length. The extra columns are not part of context_lens.
    pad_blocks = 64
    n_blocks = n_keys // INDEX_BLOCK
    q = torch.randn(
        batch, 1, INDEX_HEADS, INDEX_DIM, device=DEVICE, dtype=torch.bfloat16
    ).to(dtypes.fp8)
    weights = torch.rand(batch, INDEX_HEADS, device=DEVICE, dtype=torch.float32)
    cache = torch.empty(
        n_blocks + pad_blocks,
        INDEX_BLOCK,
        1,
        INDEX_DIM + 4,
        device=DEVICE,
        dtype=torch.uint8,
    )
    if index_cache == "random":
        # A page is INDEX_BLOCK rows of fp8 keys, then their INDEX_BLOCK fp32 scales.
        page = cache.view(n_blocks + pad_blocks, -1)
        split = INDEX_BLOCK * INDEX_DIM
        page[:, :split] = (
            torch.randn(page.shape[0], split, device=DEVICE)
            .to(dtypes.fp8)
            .view(torch.uint8)
        )
        scales = 0.5 + torch.rand(page.shape[0], INDEX_BLOCK, device=DEVICE)
        page[:, split:] = scales.view(torch.uint8)
    else:
        cache.zero_()
    table = torch.zeros(batch, n_blocks + pad_blocks, device=DEVICE, dtype=torch.int32)
    table[:, :n_blocks] = torch.arange(n_blocks, device=DEVICE)
    lens = torch.full((batch,), n_keys, device=DEVICE, dtype=torch.int32)
    logits = torch.empty(batch, n_keys, device=DEVICE, dtype=torch.float32)
    selected = torch.empty(batch, K, device=DEVICE, dtype=torch.int32)

    def logits_only():
        deepgemm_fp8_paged_mqa_logits(
            q,
            cache,
            weights,
            logits,
            lens,
            table,
            n_keys,
            Preshuffle=True,
            KVBlockSize=INDEX_BLOCK,
        )

    def topk_only():
        # Warmup populates the split workspace cache before graph capture.
        topk(logits, lens, selected, None)

    def both():
        logits_only()
        topk_only()

    return both, logits_only, topk_only


def us(value):
    return value if isinstance(value, str) else f"{value:8.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--topk", choices=("aiter", "ballot"), default="aiter")
    ap.add_argument("--index-cache", choices=("empty", "random"), default="empty")
    ap.add_argument(
        "--ballot-so", default=None, help="a prebuilt topk_ballot.so; built if absent"
    )
    args = ap.parse_args()
    torch.manual_seed(0)
    topk = aiter_call
    if args.topk == "ballot":
        check_ballot_arch()
        topk = Split(args.ballot_so or build_so())

    props = torch.cuda.get_device_properties(0)
    arch = props.gcnArchName.split(":")[0]
    print(
        f"device {props.name} {arch}  CUs {props.multi_processor_count}  "
        f"indexer heads {INDEX_HEADS}"
    )
    print(f"top-k {args.topk}  index cache {args.index_cache}")
    print(
        "times are microseconds per launch, one rank. graph is the server's decode path."
    )
    print(
        f"{'case':<28} {'con':>4} {'eager':>10} {'graph':>10} "
        f"{'x layers':>8} {'forward':>10}"
    )
    for batch in CONCURRENCY:
        for name, n_keys, layers in INDEX_CASES:
            both, logits_only, topk_only = make_indexer(
                batch, n_keys, args.index_cache, topk
            )
            for label, fn in (
                (name, both),
                (name + " logits", logits_only),
                (name + " topk", topk_only),
            ):
                eager, graph = bench(fn)
                counted = layers if label == name else 0
                forward = ""
                if counted and isinstance(graph, float):
                    forward = f"{graph * counted:8.1f}"
                elif counted and isinstance(eager, float):
                    forward = f"{eager * counted:8.1f}"
                print(
                    f"{label:<28} {batch:4d} {us(eager):>10} {us(graph):>10} "
                    f"{counted:8d} {forward:>10}"
                )


if __name__ == "__main__":
    main()
