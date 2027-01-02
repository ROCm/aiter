# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark ``pa_prefill_sparse``: sparse paged-prefill attention over two
KV sources (prefix + extend) with per-head sink. The default shapes use the
DSv4-Pro gathered widths (134 and 352 entries per token), variable length.

  # default: the two DSv4 layer classes, variable length
  python -m op_tests.op_benchmarks.triton.bench_pa_prefill_sparse

  # one shape, fixed length, packed fp8
  python -m op_tests.op_benchmarks.triton.bench_pa_prefill_sparse \\
      --shape 4096 64 512 134 1 --no-variable-len --fp8
"""

import argparse
import itertools

import torch
import triton

from aiter.ops.triton.attention.pa_prefill_sparse import pa_prefill_sparse
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import (
    get_caller_name_no_ext,
    get_shape_benchmark_object,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.utils.dsv4_sparse_attn import (
    make_pa_prefill_sparse_inputs,
    v4_pack_2buff,
)

X_NAMES = ["T", "H", "D", "prefix_len", "extend_len"]

# prefix_len is the per-token gathered width; 134/352 are the measured DSv4
# cr=128 / cr=4 widths. T is the prefill chunk's token count.
DEFAULT_SHAPES = [
    (1024, 64, 512, 134, 1),
    (1024, 64, 512, 352, 1),
    (4096, 64, 512, 134, 1),
    (4096, 64, 512, 352, 1),
    (16128, 64, 512, 134, 1),
    (16128, 64, 512, 352, 1),
]

# The KV pools are read through index gathers, so they are built once (the
# fixed set) and shared by every pool entry. Q, the index lists and the
# output rotate.
_FIXED_KEYS = ["unified_kv", "unified_kv_rope", "kv", "kv_rope", "attn_sink"]
_ROT_KEYS = [
    "q",
    "q_rope",
    "kv_indices_prefix",
    "kv_indptr_prefix",
    "kv_indices_extend",
    "kv_indptr_extend",
    "out",
]


def _pool_sizes(T, prefix_len, extend_len, args):
    # Pool size controls cache residency: the default pools are small and
    # mostly cache-resident; raise --pool until 'reuse' approaches 1.
    pages = args.pool if args.pool is not None else max(T * 4, prefix_len * 64)
    extend = (
        args.extend_pool if args.extend_pool is not None else max(T, extend_len * 64)
    )
    return pages, extend


def _make_gens(T, H, D, prefix_len, extend_len, args):
    """(fixed_gen, rot_gen) over the unit test's input builder.

    On the fp8 path a 1-wide extend pool is a placeholder, so it runs
    prefix-only there (kv and its indices are None)."""
    pages, extend = _pool_sizes(T, prefix_len, extend_len, args)
    fp8 = args.fp8
    prefix_only = fp8 and extend_len <= 1
    seeds = itertools.count(1)

    def build(seed):
        return make_pa_prefill_sparse_inputs(
            T,
            H,
            D,
            prefix_len,
            extend_len,
            total_pages=pages,
            total_extend_tokens=extend,
            variable_len=args.variable_len,
            seed=seed,
        )

    def fixed_gen():
        _, ukv, _, _, kv, _, _, sink, _ = build(0)
        if not fp8:
            return ukv, None, kv, None, sink
        ukv, ukv_rope = v4_pack_2buff(ukv)
        if prefix_only:
            return ukv, ukv_rope, None, None, sink
        kv, kv_rope = v4_pack_2buff(kv)
        return ukv, ukv_rope, kv, kv_rope, sink

    def rot_gen():
        q, _, p_idx, p_ptr, _, e_idx, e_ptr, _, _ = build(next(seeds))
        out = torch.empty(T, H, D, dtype=torch.bfloat16, device=q.device)
        q_rope = None
        if fp8:
            q, q_rope = v4_pack_2buff(q)
        if prefix_only:
            e_idx = e_ptr = None
        return q, q_rope, p_idx, p_ptr, e_idx, e_ptr, out

    return fixed_gen, rot_gen


def _kv_row_bytes(D, fp8):
    """Bytes of one KV row: D bf16 values, or a 512 B packed row + 64 bf16 RoPE."""
    return 512 + 64 * 2 if fp8 else D * 2


def _flops_bytes(T, H, D, entry, fp8):
    """FLOPs count every gathered slot. Traffic counts each distinct KV row
    once, so the bandwidth is a lower bound."""
    idx = [entry["kv_indices_prefix"]]
    if entry["kv_indices_extend"] is not None:
        idx.append(entry["kv_indices_extend"])
    n_slots = sum(i.numel() for i in idx)
    n_uniq = sum(int(torch.unique(i).numel()) for i in idx)
    flops = 4.0 * H * D * n_slots  # QK (2) + PV (2)
    kv_bytes = float(n_uniq) * _kv_row_bytes(D, fp8)
    # Q in (packed on the fp8 path), O out in bf16.
    q_bytes = float(T) * H * (640 if fp8 else D * 2)
    o_bytes = float(T) * H * D * 2
    return flops, kv_bytes + q_bytes + o_bytes


def run_benchmark(args):
    shapes = [tuple(args.shape)] if args.shape else DEFAULT_SHAPES
    # get_shape_benchmark_object takes one --shape; the default sweep has six
    benchmark = get_shape_benchmark_object(
        get_caller_name_no_ext(),
        argparse.Namespace(**{**vars(args), "shape": list(shapes[0])}),
        x_names=X_NAMES,
    )
    benchmark.x_vals = shapes
    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )
    fp8 = args.fp8

    def kernel_fn(**kw):
        pa_prefill_sparse(
            kw["q"],
            kw["unified_kv"],
            kw["kv_indices_prefix"],
            kw["kv_indptr_prefix"],
            kw["kv"],
            kw["kv_indices_extend"],
            kw["kv_indptr_extend"],
            kw["attn_sink"],
            kw["softmax_scale"],
            # the inputs have no -1 slots, so skip the per-slot sentinel check
            has_invalid=False,
            out=kw["out"],
            **(
                {
                    "q_rope": kw["q_rope"],
                    "unified_kv_rope": kw["unified_kv_rope"],
                    "kv_rope": kw["kv_rope"],
                }
                if fp8
                else {}
            ),
        )

    @triton.testing.perf_report([benchmark])
    def bench_pa_prefill_sparse(T, H, D, prefix_len, extend_len, metric, **kwargs):
        fixed_gen, rot_gen = _make_gens(T, H, D, prefix_len, extend_len, args)
        scale = float(D) ** -0.5
        pool = bencher.build_pool(
            [rot_gen],
            [_ROT_KEYS],
            inp_gen_fixed_fns=[fixed_gen, lambda: (scale,)],
            inp_fixed_keys=[_FIXED_KEYS, ["softmax_scale"]],
        )
        ms = bencher.bench(kernel_fn)
        flops, byts = _flops_bytes(T, H, D, pool[0], fp8)
        if metric == "time":
            return ms
        if metric == "throughput":
            return flops / (ms * 1e-3) / 1e12
        if metric == "bandwidth":
            return byts / (ms * 1e-3) / 1e9
        raise ValueError(f"Unknown metric: {metric}")

    bench_pa_prefill_sparse.run(
        save_path="." if args.o else None, print_data=True, show_plots=False
    )


def parse_args():
    parser = get_parser(kernel_name="pa_prefill_sparse")
    parser.add_argument(
        "--shape",
        type=int,
        nargs=5,
        metavar=("T", "H", "D", "PREFIX_LEN", "EXTEND_LEN"),
        help="One shape to benchmark. PREFIX_LEN is the per-token gathered "
        "width (DSv4: 134 for cr=128, 352 for cr=4). Default: the six DSv4 "
        "shapes.",
    )
    parser.add_argument(
        "--variable-len",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Draw per-token lengths in [1, PREFIX_LEN] instead of a uniform " "width.",
    )
    parser.add_argument(
        "--fp8",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run the DSv4 packed-fp8 path instead of bf16 (prefix-only when "
        "EXTEND_LEN is 1).",
    )
    parser.add_argument(
        "--pool",
        type=int,
        default=None,
        help="Rows in the prefix KV pool. Default is small enough that the "
        "working set is cache-resident.",
    )
    parser.add_argument(
        "--extend-pool",
        type=int,
        default=None,
        help="Rows in the extend KV pool. Default sizes it from T.",
    )
    parser.add_argument(
        "-o", action="store_true", help="Write performance results to CSV file"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
