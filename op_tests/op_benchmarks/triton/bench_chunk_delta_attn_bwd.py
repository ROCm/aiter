# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""
Performance benchmark for the chunk_delta_attn backward pass.

Runs ``chunk_kimi_delta_attn`` with inputs that require grad and times the
forward (autograd path) and the backward separately. The backward always
recomputes the forward intermediates, so its time includes that recompute.

Both are timed with ``RotatingBufferBench`` (CUDA graph replay over a rotating
pool of inputs). The backward is captured together with its forward, so it
runs on the capture stream, and is reported as (forward + backward) - forward.

Usage examples
--------------
# Sweep default shapes
python bench_chunk_delta_attn_bwd.py

# Single shape: B=2 T=4096 H=16 K=64 V=64
python bench_chunk_delta_attn_bwd.py --shape 2 4096 16 64 64

# Without safe_gate (unbounded gate)
python bench_chunk_delta_attn_bwd.py --no-safe-gate

# Save CSV
python bench_chunk_delta_attn_bwd.py -o
"""

import math
import os
import sys

# Skip CK/HIP native .so loading – Triton kernels only
os.environ.setdefault("AITER_TRITON_ONLY", "1")
os.environ.setdefault("AITER_USE_SYSTEM_TRITON", "1")


# Ensure repo root is on the path when running this script directly
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from aiter.ops.triton.kimi_delta_attn import chunk_kimi_delta_attn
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

# (B, T, H, K, V)  – representative training shapes
DEFAULT_SHAPES = [
    (1, 2048, 16, 64, 64),
    (1, 4096, 16, 64, 64),
    (1, 8192, 16, 64, 64),
    (2, 4096, 16, 64, 64),
    (4, 4096, 16, 64, 64),
    # K=V=128, sweep H and T
    (1, 4096, 32, 128, 128),
    (1, 8192, 32, 128, 128),
    (1, 8192, 64, 128, 128),
    (2, 8192, 32, 128, 128),
]

DTYPE = torch.bfloat16
DEVICE = "cuda"


def _make_inputs(B, T, H, K, V):
    """Raw leaf inputs that require grad (gate, l2norm and beta sigmoid in kernel)."""
    x = {
        "q": torch.randn(B, T, H, K, device=DEVICE, dtype=DTYPE),
        "k": torch.randn(B, T, H, K, device=DEVICE, dtype=DTYPE),
        "v": torch.randn(B, T, H, V, device=DEVICE, dtype=DTYPE),
        "g": torch.randn(B, T, H, K, device=DEVICE, dtype=DTYPE) * 0.1,
        "beta": torch.randn(B, T, H, device=DEVICE, dtype=DTYPE),
        "A_log": torch.randn(H, device=DEVICE, dtype=torch.float32).abs() * 0.5,
        "dt_bias": torch.randn(H * K, device=DEVICE, dtype=torch.float32) * 0.1,
    }
    return {n: t.requires_grad_(True) for n, t in x.items()}


def run_benchmark(args):
    if args.shape is not None:
        x_vals_list = [tuple(args.shape)]
    else:
        x_vals_list = DEFAULT_SHAPES

    bencher = RotatingBufferBench.from_dict(
        {**get_rot_bufs_kwargs(args), **get_do_bench_graph_kwargs(args)}
    )

    header = f"{'B':>4} {'T':>6} {'H':>4} {'K':>4} {'V':>4}  {'Fwd(ms)':>10}  {'Bwd(ms)':>10}"
    print(header)
    print("-" * len(header))

    rows = []
    for B, T, H, K, V in x_vals_list:
        torch.manual_seed(0)
        kwargs = {
            "scale": 1.0 / math.sqrt(K),
            "use_gate_in_kernel": True,
            "use_qk_l2norm_in_kernel": True,
            "use_beta_sigmoid_in_kernel": True,
            "safe_gate": not args.no_safe_gate,
            "lower_bound": None if args.no_safe_gate else -5.0,
        }

        def gen(B=B, T=T, H=H, K=K, V=V):
            leaves = _make_inputs(B, T, H, K, V)
            do = torch.randn(B, T, H, V, device=DEVICE, dtype=DTYPE)
            return leaves, do

        bencher.build_pool([gen], [("leaves", "do")])

        def fwd(leaves, do, kwargs=kwargs):
            return chunk_kimi_delta_attn(**leaves, **kwargs)[0]

        def fwd_bwd(leaves, do, kwargs=kwargs):
            o = chunk_kimi_delta_attn(**leaves, **kwargs)[0]
            return torch.autograd.grad(o, tuple(leaves.values()), do)

        fwd_ms = bencher.bench(fwd)
        bwd_ms = bencher.bench(fwd_bwd) - fwd_ms
        bencher.rot_bufs = None

        print(f"{B:>4} {T:>6} {H:>4} {K:>4} {V:>4}  {fwd_ms:>10.4f}  {bwd_ms:>10.4f}")
        rows.append((B, T, H, K, V, fwd_ms, bwd_ms))

    if args.o:
        import csv

        fname = f"{get_caller_name_no_ext()}.csv"
        with open(fname, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["B", "T", "H", "K", "V", "Fwd_ms", "Bwd_ms"])
            w.writerows(rows)
        print(f"\nSaved to {fname}")


def parse_args(args=None):
    parser = get_parser(kernel_name="chunk_delta_attn backward")
    # A K=V=128 entry is 0.3-1 GB with its autograd graph, so keep the pool and
    # each captured graph small (as bench_mha.py does for its backward).
    override_parser_action(parser, action="--rot-bufs-min-pool-len", default=2)
    override_parser_action(parser, action="--graph-kernels-per-graph", default=20)
    override_parser_action(parser, action="--graph-warmup-replays", default=1)
    override_parser_action(parser, action="--graph-num-replays", default=3)
    parser.add_argument(
        "--shape",
        type=int,
        nargs=5,
        metavar=("B", "T", "H", "K", "V"),
        help="Single shape to benchmark instead of the default sweep.",
    )
    parser.add_argument(
        "--no-safe-gate",
        action="store_true",
        help="Run without safe_gate (and without lower_bound).",
    )
    parser.add_argument(
        "-o",
        action="store_true",
        help="Write results to a CSV file in the current directory.",
    )
    return parser.parse_args(args=args)


def main(args=None):
    run_benchmark(parse_args(args=args))


if __name__ == "__main__":
    main()
