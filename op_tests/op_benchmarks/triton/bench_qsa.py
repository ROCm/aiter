# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark for QSA paged token selection and sparse paged GQA.

Shapes from Qwen3.8-Flash-Next-120B:
  index_heads=4, index_dim=128, compress_ratio=4, budget=2048,
  query_heads=24, query_dim=256, kv_heads=2, block_size=64.

Usage:
    python op_tests/op_benchmarks/triton/bench_qsa.py
    python op_tests/op_benchmarks/triton/bench_qsa.py --op select
    python op_tests/op_benchmarks/triton/bench_qsa.py --op gqa --metric bandwidth
    python op_tests/op_benchmarks/triton/bench_qsa.py --op logits \
        --index-dtype fp4 --stacked-decode
    python op_tests/op_benchmarks/triton/bench_qsa.py --op gqa --kv-dtype fp8
    python op_tests/op_benchmarks/triton/bench_qsa.py --qwen4 --tp-size 2 \
        --rot-bufs-min-pool-len 16 --graph-kernels-per-graph 128
"""

import functools
import json
import math
from pathlib import Path

import torch
import triton

from aiter import logger
from aiter.ops.qsa import (
    qsa_cache_row_layout,
    qsa_paged_mqa_logits,
    qsa_select_paged_tokens,
    qsa_store_quantized_rows,
)
from aiter.ops.triton.attention.qsa import qsa_sparse_paged_gqa
from aiter.ops.triton.utils._triton import arch_info
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
    override_parser_action,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import get_caller_name_no_ext
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.utils.qsa_test_utils import _make_bf16_gqa_metadata

# Qwen3.8-Flash-Next-120B model config
BLOCK_SIZE = 64
RATIO = 4
COMPRESSED_PAGE_SIZE = BLOCK_SIZE // RATIO  # 16
INDEX_HEADS = 4
INDEX_DIM = 128
QUERY_HEADS = 24
QUERY_DIM = 256
KV_HEADS = 2
BUDGET = 2048


def _quantize(values, fmt):
    """Paged `values` `[pages, page, heads, dim]` stored in `fmt`, as
    (cache, scale)."""
    if fmt == "bf16":
        return values, None
    pages, page, heads, dim = values.shape
    layout = qsa_cache_row_layout(fmt, dim)
    cache = torch.empty(
        pages, page, heads, layout.dim, dtype=layout.dtype, device="cuda"
    )
    scale = torch.empty(
        pages, page, heads, *layout.scale_tail, dtype=layout.scale_dtype, device="cuda"
    )
    slots = torch.arange(pages * page, device="cuda")
    qsa_store_quantized_rows(cache, scale, slots, values.view(-1, heads, dim))
    return cache, scale


def _row_bytes(fmt, dim):
    """Bytes of one cached row including its scale."""
    layout = qsa_cache_row_layout(fmt, dim)
    scale_bytes = 0
    if layout.scale_tail is not None:
        scale_bytes = math.prod(layout.scale_tail) * layout.scale_dtype.itemsize
    return layout.dim * layout.dtype.itemsize + scale_bytes


# Minimum size of the quantized paged KV cache (keys + values + scales).
# We want KV cache size larger than HW caches so rotating buffers can be read
# from memory.
MIN_KV_CACHE_BYTES = 4 * 1024**3  # 4 GiB


def _page_counts(batch, context_len, kv_dtype=None):
    """Pages per request and pool size. With `kv_dtype`, the pool grows until
    its quantized keys + values reach MIN_KV_CACHE_BYTES."""
    pages_per_req = (context_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    total_pages = batch * pages_per_req
    if kv_dtype is not None:
        # Bytes of one page of keys plus values, after quantization (scales included).
        page_bytes = 2 * BLOCK_SIZE * KV_HEADS * _row_bytes(kv_dtype, QUERY_DIM)
        total_pages = max(total_pages, -(-MIN_KV_CACHE_BYTES // page_bytes))
    return pages_per_req, total_pages


def _make_kv_cache(batch, context_len, kv_dtype):
    """Paged KV cache: keys/values (and their scales) at total_pages capacity.

    qsa_sparse_paged_gqa gathers only `selected`'s topk rows out of this per
    call, so bench_gqa builds it once per shape (as a fixed, shared pool
    field) instead of once per pool entry -- regenerating the full capacity
    every entry would pay for, and count toward sizing, bytes the kernel
    never reads most of.
    """
    _, total_pages = _page_counts(batch, context_len, kv_dtype)
    keys = torch.randn(
        total_pages,
        BLOCK_SIZE,
        KV_HEADS,
        QUERY_DIM,
        dtype=torch.bfloat16,
        device="cuda",
    )
    values = torch.randn_like(keys)
    keys, k_scale = _quantize(keys, kv_dtype)
    values, v_scale = _quantize(values, kv_dtype)
    return keys, values, k_scale, v_scale


def _make_scenario(batch, tokens_per_seq, context_len, index_dtype, kv_dtype=None):
    """Build the per-token positions/select-scratch/query tensors for a
    multi-request paged QSA scenario (everything but the paged KV cache
    itself -- see _make_kv_cache).

    Args:
        batch: number of requests
        tokens_per_seq: tokens per request (1 for decode, >1 for prefill/verify)
        context_len: context length per request
        index_dtype: compressed index-key cache format (bf16 / fp8 / fp4)
        kv_dtype: KV cache format; when set, size the pool as _make_kv_cache does
    """
    rows = batch * tokens_per_seq
    pages_per_req, total_pages = _page_counts(batch, context_len, kv_dtype)

    positions = torch.arange(rows, dtype=torch.int32, device="cuda")
    for b in range(batch):
        start = b * tokens_per_seq
        positions[start : start + tokens_per_seq] = torch.arange(
            context_len - tokens_per_seq,
            context_len,
            dtype=torch.int32,
            device="cuda",
        )

    tables = torch.randint(
        0, total_pages, (batch, pages_per_req), dtype=torch.int32, device="cuda"
    )
    requests = torch.arange(batch, dtype=torch.int32, device="cuda").repeat_interleave(
        tokens_per_seq
    )
    lengths = torch.full((batch,), context_len, dtype=torch.int32, device="cuda")

    index_q = torch.randn(
        rows, INDEX_HEADS, INDEX_DIM, dtype=torch.bfloat16, device="cuda"
    )
    compressed = torch.randn(
        total_pages,
        COMPRESSED_PAGE_SIZE,
        1,
        INDEX_DIM,
        dtype=torch.bfloat16,
        device="cuda",
    )
    compressed, compressed_scale = _quantize(compressed, index_dtype)
    query = torch.randn(
        rows, QUERY_HEADS, QUERY_DIM, dtype=torch.bfloat16, device="cuda"
    )
    return (
        positions,
        tables,
        requests,
        lengths,
        index_q,
        compressed,
        compressed_scale,
        query,
        rows,
        total_pages,
        pages_per_req,
    )


# -- qsa_select_paged_tokens / qsa_paged_mqa_logits -----------------------

# (batch, tokens_per_seq, context_len)
_SELECT_SHAPES = [
    # decode: single request
    (1, 1, 4096),
    (1, 1, 16384),
    (1, 1, 65536),
    # decode: concurrent requests
    (16, 1, 4096),
    (32, 1, 4096),
    (64, 1, 4096),
    (128, 1, 4096),
    # MTP verification
    (16, 3, 4096),
    (32, 3, 4096),
    (9, 4, 8192),
    # prefill
    (1, 1024, 4096),
    (1, 4096, 4096),
]


def _select_output_width(pages_per_req):
    """Width of qsa_select_paged_tokens' expanded int32 output."""
    columns = pages_per_req * COMPRESSED_PAGE_SIZE
    return min(BUDGET // RATIO, columns) * RATIO + RATIO - 1


def _generate_select_pool_inputs(
    batch, tokens_per_seq, context_len, index_dtype, with_out
):
    """select/logits never read query -- _make_scenario only builds it because
    bench_gqa's generator needs it too. Drop it here rather than pay for
    (and count toward sizing) a tensor this call path never touches.

    With `with_out`, also build select's expanded output so it rotates with
    the pool instead of reusing one address across graph replays."""
    (
        positions,
        tables,
        requests,
        lengths,
        index_q,
        compressed,
        compressed_scale,
        _query,
        rows,
        total_pages,
        pages_per_req,
    ) = _make_scenario(batch, tokens_per_seq, context_len, index_dtype)
    out = None
    if with_out:
        out = torch.empty(
            rows, _select_output_width(pages_per_req), dtype=torch.int32, device="cuda"
        )
    return (
        positions,
        tables,
        requests,
        lengths,
        index_q,
        compressed,
        compressed_scale,
        out,
        rows,
        total_pages,
        pages_per_req,
    )


_SELECT_POOL_FIELDS = [
    "positions",
    "tables",
    "requests",
    "lengths",
    "index_q",
    "compressed",
    "compressed_scale",
    "out",
    "rows",
    "total_pages",
    "pages_per_req",
]
# logits has no output argument: "_" drops the unused `out` slot.
_LOGITS_POOL_FIELDS = [
    "_" if field == "out" else field for field in _SELECT_POOL_FIELDS
]


def _make_select_kernel_fn(name, stacked_decode):
    def kernel_fn(
        index_q,
        compressed,
        compressed_scale,
        tables,
        requests,
        positions,
        lengths,
        out=None,
        **_,
    ):
        kwargs = {
            "compressed_k_scale": compressed_scale,
            "stacked_decode": stacked_decode,
        }
        if name == "logits":
            qsa_paged_mqa_logits(
                index_q,
                compressed,
                tables,
                requests,
                positions,
                lengths,
                RATIO,
                **kwargs,
            )
        else:
            qsa_select_paged_tokens(
                index_q,
                compressed,
                tables,
                requests,
                positions,
                lengths,
                BUDGET,
                RATIO,
                out=out,
                **kwargs,
            )

    return kernel_fn


def bench_select(args):
    unit = "ms" if args.metric == "time" else "GB/s"
    name = "logits" if args.op == "logits" else "select"
    fn_name = "qsa_paged_mqa_logits" if name == "logits" else "qsa_select_paged_tokens"
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    config = triton.testing.Benchmark(
        x_names=["batch", "tokens_per_seq", "context_len"],
        x_vals=_SELECT_SHAPES,
        line_arg="provider",
        line_vals=[name],
        line_names=[f"{fn_name} ({unit})"],
        styles=[("blue", "-")],
        ylabel=unit,
        plot_name=get_caller_name_no_ext() + "_" + name,
        args={},
    )

    @triton.testing.perf_report([config])
    def _run(batch, tokens_per_seq, context_len, provider):
        torch.manual_seed(42)
        pool_gen = functools.partial(
            _generate_select_pool_inputs,
            batch,
            tokens_per_seq,
            context_len,
            args.index_dtype,
            name == "select",
        )
        fields = _SELECT_POOL_FIELDS if name == "select" else _LOGITS_POOL_FIELDS
        rot_bufs = bencher.build_pool([pool_gen], [fields])
        pages_per_req = rot_bufs[0]["pages_per_req"]
        columns = pages_per_req * COMPRESSED_PAGE_SIZE
        rows = rot_bufs[0]["rows"]
        elem = 2  # bf16

        ms = bencher.bench(_make_select_kernel_fn(name, args.stacked_decode))
        if args.metric == "time":
            return ms
        # Count only bytes that rotate through the pool. The wrappers allocate
        # logits and selected groups internally, so graph replay reuses their
        # addresses and they stay in cache.
        mem = rows * INDEX_HEADS * INDEX_DIM * elem + batch * columns * _row_bytes(
            args.index_dtype, INDEX_DIM
        )
        if name == "select":
            mem += rows * _select_output_width(pages_per_req) * 4  # int32 output
        return mem * 1e-9 / (ms * 1e-3)

    _run.run(save_path="." if args.o else None, print_data=True, show_plots=False)


# -- qsa_sparse_paged_gqa ------------------------------------------------

# (batch, tokens_per_seq, context_len)
_GQA_SHAPES = [
    # decode: single request
    (1, 1, 4096),
    (1, 1, 16384),
    (1, 1, 65536),
    # decode: concurrent requests
    (16, 1, 4096),
    (32, 1, 4096),
    (64, 1, 4096),
    (128, 1, 4096),
    # MTP verification
    (16, 3, 4096),
    (32, 3, 4096),
    (9, 4, 8192),
    # prefill
    (1, 1024, 4096),
    (1, 4096, 4096),
]


def _generate_gqa_pool_entry(batch, tokens_per_seq, context_len, index_dtype, kv_dtype):
    """query/selected/tables/requests + the scalars vary per pool entry, so
    replaying through the pool exercises different gather indices into the
    shared keys/values (built once per shape -- see _make_kv_cache and
    bench_gqa's gens_fixed).

    qsa_sparse_paged_gqa needs qsa_select_paged_tokens' output as input, so
    each pool entry primes it the same way moe2 is primed by moe1's output in
    the MoE benchmarks: one untimed call ahead of time, per entry.
    """
    (
        positions,
        tables,
        requests,
        lengths,
        index_q,
        compressed,
        compressed_scale,
        query,
        rows,
        total_pages,
        pages_per_req,
    ) = _make_scenario(batch, tokens_per_seq, context_len, index_dtype, kv_dtype)
    selected = qsa_select_paged_tokens(
        index_q,
        compressed,
        tables,
        requests,
        positions,
        lengths,
        BUDGET,
        RATIO,
        compressed_k_scale=compressed_scale,
    )
    return (query, selected, tables, requests, rows, total_pages, pages_per_req)


_GQA_POOL_FIELDS = [
    "query",
    "selected",
    "tables",
    "requests",
    "rows",
    "total_pages",
    "pages_per_req",
]
_GQA_FIXED_FIELDS = ["keys", "values", "k_scale", "v_scale"]


def _make_gqa_kernel_fn(batch, tokens_per_seq, provider):
    def kernel_fn(
        query, keys, values, k_scale, v_scale, selected, tables, requests, **_
    ):
        # "gqa" runs the default (Triton) kernel; "gqa_gluon" the gfx950 Gluon one.
        qsa_sparse_paged_gqa(
            query,
            keys,
            values,
            selected,
            tables,
            requests,
            num_decode_requests=batch if tokens_per_seq == 1 else None,
            k_scale=k_scale,
            v_scale=v_scale,
            backend="gluon" if provider == "gqa_gluon" else None,
        )

    return kernel_fn


def bench_gqa(args):
    unit = "ms" if args.metric == "time" else "GB/s"
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    config = triton.testing.Benchmark(
        x_names=["batch", "tokens_per_seq", "context_len"],
        x_vals=_GQA_SHAPES,
        line_arg="provider",
        line_vals=["gqa", "gqa_gluon"],
        line_names=[
            f"qsa_sparse_paged_gqa ({unit})",
            f"qsa_sparse_paged_gqa, Gluon kernel ({unit})",
        ],
        styles=[("green", "-"), ("blue", "-")],
        ylabel=unit,
        plot_name=get_caller_name_no_ext() + "_gqa",
        args={},
    )

    @triton.testing.perf_report([config])
    def _run(batch, tokens_per_seq, context_len, provider):
        # The Gluon kernel is gfx950 only.
        if provider == "gqa_gluon" and arch_info.get_arch() != "gfx950":
            return float("nan")
        torch.manual_seed(42)
        pool_gen = functools.partial(
            _generate_gqa_pool_entry,
            batch,
            tokens_per_seq,
            context_len,
            args.index_dtype,
            args.kv_dtype,
        )
        fixed_gen = functools.partial(_make_kv_cache, batch, context_len, args.kv_dtype)
        rot_bufs = bencher.build_pool(
            [pool_gen],
            [_GQA_POOL_FIELDS],
            inp_gen_fixed_fns=[fixed_gen],
            inp_fixed_keys=[_GQA_FIXED_FIELDS],
        )
        rows = rot_bufs[0]["rows"]
        topk = rot_bufs[0]["selected"].shape[1]
        elem = 2  # bf16

        kernel_fn = _make_gqa_kernel_fn(batch, tokens_per_seq, provider)
        ms = bencher.bench(kernel_fn)
        if args.metric == "time":
            return ms
        kv_row = _row_bytes(args.kv_dtype, QUERY_DIM)
        mem = (
            rows * QUERY_HEADS * QUERY_DIM * elem
            + rows * topk * KV_HEADS * kv_row * 2  # K + V
            + rows * topk * 4  # int32 indices
            + rows * QUERY_HEADS * QUERY_DIM * elem  # output
        )
        return mem * 1e-9 / (ms * 1e-3)

    _run.run(save_path="." if args.o else None, print_data=True, show_plots=False)


# -- Qwen4 BF16 sparse paged GQA ------------------------------------------


def make_qwen4_gqa_pool(args, batch, query_tokens):
    """Build rotating selections into one large BF16 KV pool."""
    heads, kv_heads = 16 // args.tp_size, max(1, 2 // args.tp_size)
    page_bytes = 2 * args.page_size * kv_heads * 256 * 2
    pages = int(args.kv_pool_gib * 1024**3) // page_bytes
    if pages < batch * triton.cdiv(args.context_length, args.page_size):
        raise ValueError("KV pool cannot hold the requested contexts")
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    metadata = functools.partial(
        _make_bf16_gqa_metadata,
        batch,
        query_tokens,
        heads,
        args.page_size,
        args.context_length,
        pages,
    )

    def fixed():
        k = torch.randn(
            pages, args.page_size, kv_heads, 256, dtype=torch.bfloat16, device="cuda"
        )
        return k, torch.randn_like(k)

    bencher.build_pool(
        [metadata],
        [["q", "logical_indices", "block_table", "token_to_request"]],
        inp_gen_fixed_fns=[fixed],
        inp_fixed_keys=[["k_cache", "v_cache"]],
    )
    return bencher


def bench_qwen4_gqa(args):
    """Measure decode and four-query verify at the selected TP layout."""
    results = []
    for query_tokens in args.query_tokens:
        for batch in args.batch_sizes:
            torch.manual_seed(321)
            bencher = make_qwen4_gqa_pool(args, batch, query_tokens)
            us = bencher.bench(qsa_sparse_paged_gqa) * 1000
            result = {
                "tp_size": args.tp_size,
                "batch": batch,
                "query_tokens": query_tokens,
                "query_rows": batch * query_tokens,
                "context": args.context_length,
                "page_size": args.page_size,
                "kv_pool_gib": args.kv_pool_gib,
                "rotations": len(bencher.rot_bufs),
                "latency_us": us,
            }
            results.append(result)
            logger.info("Qwen4 GQA: %s", result)
            del bencher
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(results, indent=2) + "\n")


# -- main -----------------------------------------------------------------


def parse_args():
    parser = get_parser(kernel_name="QSA")
    override_parser_action(
        parser, action="--metric", choices=["time", "bandwidth"], default="time"
    )
    parser.add_argument(
        "--op",
        choices=["select", "logits", "gqa", "all"],
        default="all",
        help="Which op to benchmark (default: all)",
    )
    parser.add_argument(
        "--index-dtype",
        choices=["bf16", "fp8", "fp4"],
        default="bf16",
        help="Compressed index-key cache format for select / logits",
    )
    parser.add_argument(
        "--kv-dtype",
        choices=["bf16", "fp8"],
        default="bf16",
        help="K/V cache format for gqa",
    )
    parser.add_argument(
        "--stacked-decode",
        action="store_true",
        default=False,
        help="Score decode-sized calls with the stacked-head MFMA scorer",
    )
    parser.add_argument("--qwen4", action="store_true", help="Benchmark BF16 Qwen4 GQA")
    parser.add_argument("--tp-size", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32]
    )
    parser.add_argument(
        "--query-tokens", type=int, nargs="+", choices=(1, 4), default=[1, 4]
    )
    parser.add_argument("--page-size", type=int, choices=(1, 16, 64), default=1)
    parser.add_argument("--context-length", type=int, default=8000)
    parser.add_argument("--kv-pool-gib", type=float, default=8.0)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("-o", action="store_true", default=False)
    args = parser.parse_args()
    if args.qwen4 and (
        min(args.batch_sizes) < 1
        or args.context_length < BUDGET
        or args.kv_pool_gib <= 0
        or args.kv_dtype != "bf16"
    ):
        parser.error(
            "Qwen4 needs positive batch/pool sizes, context >= 2048 and BF16 KV"
        )
    return args


def main():
    args = parse_args()
    torch.manual_seed(0)
    if args.qwen4:
        bench_qwen4_gqa(args)
        return

    if args.op in ("select", "logits", "all"):
        bench_select(args)

    if args.op in ("gqa", "all"):
        bench_gqa(args)


if __name__ == "__main__":
    main()
