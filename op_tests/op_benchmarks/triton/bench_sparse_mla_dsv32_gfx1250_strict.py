# SPDX-License-Identifier: MIT
"""Rotating-buffer packed FP8 sparse MLA latency for K3.1 Pro TP4 on A0."""

import argparse
from functools import partial

import torch
import triton.testing

from aiter.ops.triton.attention.sparse_mla import (
    is_gfx1250_strict_fp8_dsv32_mla_supported,
    sparse_mla_fwd,
)
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_do_bench_graph_kwargs,
    get_parser,
    get_rot_bufs_kwargs,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import (
    get_shape_benchmark_object,
)
from op_tests.op_benchmarks.triton.utils.rotating_buffer_bench import (
    RotatingBufferBench,
)
from op_tests.triton_tests.attention.test_gfx1250_fp8_sparse_mla import (
    SCALE,
    make_packed_qkv,
)

HEADS = 24
CONTEXT = 8192
CASES = (
    # Query rows, active requests, attended slots per query.
    (1, 1, 512),
    (1, 1, 2048),
    (8, 8, 2048),
    (32, 32, 512),
    (32, 32, 2048),
    (128, 128, 2048),
    (256, 1, 2048),
    (1024, 1, 2048),
    (4096, 4, 2048),
)


def make_inputs(rows, requests, topk):
    device = "cuda"
    context = topk if topk < 2048 else max(topk, CONTEXT)
    q, kv = make_packed_qkv(rows, HEADS, requests * context, device=device)
    out = torch.empty((rows, HEADS, 512), device=device, dtype=torch.bfloat16)
    columns = torch.arange(topk, device=device, dtype=torch.int32)
    if topk == context:
        ids = columns.expand(rows, -1)
    else:
        # A window into a shuffled pool gives each query distinct sparse slots.
        slots = torch.randperm(context, device=device, dtype=torch.int32)
        starts = torch.randint(context, (rows, 1), device=device, dtype=torch.int32)
        ids = slots[(starts + columns) % context]
    request_base = torch.arange(rows, device=device, dtype=torch.int32)
    request_base = request_base // (rows // requests) * context
    indices = (ids + request_base[:, None]).flatten()
    indptr = torch.arange(rows + 1, device=device, dtype=torch.int32) * topk
    return q, kv, indptr, indices, out


def main():
    parser = get_parser(kernel_name="gfx1250-strict packed FP8 sparse MLA")
    parser.set_defaults(metric="time", graph_kernels_per_graph=10)
    parser.add_argument(
        "--rot-bufs-max-pool-len",
        type=int,
        default=1024,
        help="Cap rotating sets independently of the minimum graph call count.",
    )
    parser.epilog = "Use --shape QUERY_ROWS REQUESTS TOPK to override the TP4 sweep."
    args = parser.parse_args()
    if args.metric != "time":
        parser.error("this benchmark reports --metric time only")
    if args.rot_bufs_max_pool_len < args.rot_bufs_min_pool_len:
        parser.error("--rot-bufs-max-pool-len must be at least the minimum pool length")
    shapes = [args.shape] if args.shape is not None else CASES
    for shape in shapes:
        if len(shape) != 3 or min(shape) <= 0 or shape[0] % shape[1]:
            parser.error(
                "--shape requires positive ROWS REQUESTS TOPK; "
                "ROWS must be divisible by REQUESTS"
            )
    if not torch.cuda.is_available() or not is_gfx1250_strict_fp8_dsv32_mla_supported():
        raise SystemExit("Requires a gfx1250-strict GPU")
    torch.manual_seed(7)
    config = get_shape_benchmark_object(
        "sparse_mla_dsv32_gfx1250_strict",
        argparse.Namespace(**(vars(args) | {"shape": shapes[0]})),
        x_names=["rows", "requests", "topk"],
    )
    config.x_vals = shapes
    pool_kwargs = get_rot_bufs_kwargs(args)
    # Small decode inputs need many sets to approach the cache target.
    # The harness grows capture to fit; large cases keep short graphs.
    pool_kwargs["max_pool_len"] = args.rot_bufs_max_pool_len
    bencher = RotatingBufferBench.from_dict(
        pool_kwargs | get_do_bench_graph_kwargs(args)
    )
    op = partial(sparse_mla_fwd, softmax_scale=SCALE)

    @triton.testing.perf_report(config)
    def benchmark(rows, requests, topk, unit, metric):
        pool = bencher.build_pool(
            [partial(make_inputs, rows, requests, topk)],
            [["q", "kv_buffer", "kv_indptr", "kv_indices", "out"]],
        )
        pool_bytes = sum(t.nbytes for entry in pool for t in entry.values())
        print(
            f"rows={rows} requests={requests} topk={topk}: "
            f"{len(pool)} rotating sets, {pool_bytes / 2**20:.1f} MiB allocated"
        )
        # One timed call includes attention and the split-K merge, if selected.
        return bencher.bench(op)

    benchmark.run(print_data=True)


if __name__ == "__main__":
    main()
