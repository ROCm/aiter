# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Benchmark for sparse_mla_fwd (gluon MLA; gfx950 and gfx942).

Separated rope by default; --qk_rope_head_dim 0 runs the rope-free geometry.
The cache is flushed between iterations by default. Leaving it warm lets the loop
re-read its KV and flatters decode shapes badly.

Archs with an fp8_scalar cache run three series.
Other archs run only the bf16 cache.

Usage:
  python op_tests/op_benchmarks/triton/bench_sparse_mla.py
  python op_tests/op_benchmarks/triton/bench_sparse_mla.py --num_seqs 1 --num_tokens 8192
  python op_tests/op_benchmarks/triton/bench_sparse_mla.py --num_seqs 64 --metric bandwidth
  python op_tests/op_benchmarks/triton/bench_sparse_mla.py --qk_rope_head_dim 0
  python op_tests/op_benchmarks/triton/bench_sparse_mla.py --num_heads 64 \
      --num_seqs 1 2 4 8 12 16 24 32 --has_invalid
"""

import torch
import triton
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

from aiter.ops.triton.attention.sparse_mla import (
    FP8_ARCHS,
    FP8_SCALAR_ARCHS,
    SUPPORTED_ARCHS,
    sparse_mla_fwd,
)
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.types import get_fp8_e4m3_dtype
from op_tests.op_benchmarks.triton.utils.argparse import (
    get_parser,
    override_parser_action,
)
from op_tests.op_benchmarks.triton.utils.benchmark_utils import (
    get_caller_name_no_ext,
)

KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
D_QK = KV_LORA_RANK + QK_ROPE_HEAD_DIM
E4M3_DTYPE = get_fp8_e4m3_dtype()
E4M3_MAX = torch.finfo(E4M3_DTYPE).max

# Picks up the main kernel and _sparse_mla_reduce, nothing else.
KERNEL_MATCH = "_sparse_mla"
FLUSH_BYTES = 512 << 20

_flush_buf = None


def flush_l2():
    global _flush_buf
    if _flush_buf is None:
        _flush_buf = torch.empty(FLUSH_BYTES, dtype=torch.uint8, device="cuda")
    _flush_buf.fill_(1)


def device_time_ms(func, warmup=25, rep=100, flush=True):
    for _ in range(warmup):
        if flush:
            flush_l2()
        func()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(rep):
            if flush:
                flush_l2()
            func()
        torch.cuda.synchronize()
    total = sum(
        e.self_device_time_total
        for e in prof.key_averages()
        if e.device_type == DeviceType.CUDA
        and KERNEL_MATCH in e.key
        and e.self_device_time_total > 0
    )
    if total == 0:
        raise RuntimeError(f"no kernel matching {KERNEL_MATCH!r} was profiled")
    return total / rep / 1e3


def bytes_moved(
    num_tokens, num_heads, nnz, kv_elem_bytes, q_elem_bytes, d_qk=D_QK, num_idx=None
):
    """Bytes the launch actually moves, counting rows as gathered.

    Split-K partials are left out: the split count is the kernel's own decision,
    so when it does split, that traffic lands in the time but not here.
    num_idx: length of the index stream when it also holds -1 padding.
    """
    kv = nnz * d_qk * kv_elem_bytes  # the gather, and the bulk of it
    idx = (nnz if num_idx is None else num_idx) * 4  # int32 index stream, read once
    q = num_tokens * num_heads * d_qk * q_elem_bytes
    out = num_tokens * num_heads * KV_LORA_RANK * 2
    return kv + idx + q + out


def build_case(
    num_seqs,
    num_tokens,
    num_heads,
    context,
    topk,
    d_qk=D_QK,
    device="cuda",
    padded=False,
):
    """Build one launch the way vLLM's sparse-MLA path lays it out.

    Every sequence owns its own slice of the pool, so there is no cross-request
    KV sharing to inflate the cache hit rate. Per-token KV length is
    min(pos + 1, topk), which is what the index converter emits. padded: each
    token's list is a row of a [C, topk] table padded with -1 (has_invalid=True).
    """
    torch.manual_seed(0)
    gen = torch.Generator(device=device).manual_seed(1)
    pool = num_seqs * context

    kv = torch.randn(pool, d_qk, dtype=torch.bfloat16, device=device) * 0.125
    q = (
        torch.randn(
            num_seqs * num_tokens,
            num_heads,
            d_qk,
            dtype=torch.bfloat16,
            device=device,
        )
        * 0.125
    )

    rows, lens = [], []
    for s in range(num_seqs):
        base = s * context
        for t in range(num_tokens):
            pos = context - 1 if num_tokens == 1 else t
            if pos + 1 <= topk:
                sel = torch.arange(
                    pos + 1, dtype=torch.int64, device=device
                )  # everything fits
            else:
                sel = torch.randperm(pos + 1, generator=gen, device=device)[:topk]
            row = (sel + base).to(torch.int32)
            if padded:
                row = torch.cat([row, row.new_full((topk - row.numel(),), -1)])
            rows.append(row)
            lens.append(row.numel())

    indices = torch.cat(rows)
    if padded:
        indices = indices.view(len(lens), topk)  # a [C, topk] table
    indptr = torch.zeros(len(lens) + 1, dtype=torch.int32, device=device)
    indptr[1:] = torch.tensor(lens, dtype=torch.int32, device=device).cumsum(0)

    # The two fp8-cache series read this per-tensor encoding. The bf16-cache
    # series reads kv as it is.
    scale = (kv.float().abs().amax() / E4M3_MAX).clamp_min(1e-30).reshape(1)
    kv_fp8 = ((kv.float() / scale).clamp(-E4M3_MAX, E4M3_MAX).to(E4M3_DTYPE)).view(
        torch.uint8
    )

    return q, kv, kv_fp8, scale, indices, indptr


def run_benchmark(args):
    if args.metric == "time":
        ylabel = "Time (ms)"
    elif args.metric == "throughput":
        ylabel = "TFLOPs"
    else:
        ylabel = "GB/s"

    x_vals_list = [
        [
            "decode" if tokens == 1 else "prefill",
            seqs,
            tokens,
            args.num_heads,
            args.context,
            args.topk,
        ]
        for seqs in args.num_seqs
        for tokens in args.num_tokens
    ]

    # sparse_mla_fwd raises on an fp8 cache outside FP8_SCALAR_ARCHS, and
    # triton's harness does not catch it, so drop those series instead.
    dot_vals = ["bf16"]
    dot_names = ["bf16 cache"]
    dot_styles = [("green", "-")]
    if arch_info.get_arch() in FP8_SCALAR_ARCHS:
        dot_vals += ["fp8-bf16", "fp8"]
        dot_names += ["fp8 cache, bf16 dots", "fp8 cache, fp8 dots"]
        dot_styles += [("darkorange", "-"), ("blue", "-")]
    else:
        print(
            f"note: skipping the fp8-cache series, {arch_info.get_arch()} has no "
            "fp8 cache"
        )

    benchmark = triton.testing.Benchmark(
        x_names=["phase", "num_seqs", "num_tokens", "num_heads", "context", "topk"],
        x_vals=x_vals_list,
        line_arg="dots",
        line_vals=dot_vals,
        line_names=dot_names,
        styles=dot_styles,
        ylabel=ylabel,
        plot_name=get_caller_name_no_ext(),
        args={"metric": args.metric},
    )

    @triton.testing.perf_report([benchmark])
    def bench_sparse_mla(
        phase, num_seqs, num_tokens, num_heads, context, topk, dots, metric, **kwargs
    ):
        rope = args.qk_rope_head_dim
        d_qk = KV_LORA_RANK + rope
        q, kv, kv_fp8, kv_scale, indices, indptr = build_case(
            num_seqs,
            num_tokens,
            num_heads,
            context,
            topk,
            d_qk=d_qk,
            padded=args.has_invalid,
        )
        sm_scale = d_qk**-0.5
        out = torch.empty(
            q.shape[0],
            num_heads,
            KV_LORA_RANK,
            dtype=torch.bfloat16,
            device=q.device,
        )
        fp8_cache = dots != "bf16"
        precision = "fp8" if dots == "fp8" else "bf16"
        if fp8_cache:
            cache, scale, q_scale = kv_fp8, kv_scale, None
            if precision == "fp8" and arch_info.get_arch() in FP8_ARCHS:
                # Hand q over already quantized, the way production does. The
                # other archs take bf16 q only and quantize it inside the kernel.
                q_scale = (
                    (q.float().abs().amax() / E4M3_MAX).clamp_min(1e-30).reshape(1)
                )
                q = (q.float() / q_scale).clamp(-E4M3_MAX, E4M3_MAX).to(E4M3_DTYPE)
        else:
            cache, scale, q_scale = kv, None, None

        def func():
            # out= is supplied, so the returned pair is not needed
            sparse_mla_fwd(
                q,
                cache,
                indptr,
                indices,
                sm_scale,
                kv_scale=scale,
                qk_rope_head_dim=rope,
                q_scale=q_scale,
                dot_precision=precision,
                has_invalid=args.has_invalid,
                out=out,
            )

        time_ms = device_time_ms(func, flush=not args.no_flush_l2)

        num_idx = int(indptr[-1].item())
        nnz = int((indices >= 0).sum().item())  # -1 padding gathers no cache row
        num_tokens = q.shape[0]
        # QK reads the whole row, PV only the latent half
        flops = 2.0 * num_heads * nnz * (d_qk + KV_LORA_RANK)
        moved = bytes_moved(
            num_tokens,
            num_heads,
            nnz,
            cache.element_size(),
            q.element_size(),
            d_qk=d_qk,
            num_idx=num_idx,
        )

        if metric == "time":
            return time_ms
        if metric == "throughput":
            return flops / (time_ms * 1e-3) / 1e12
        return moved / (time_ms * 1e-3) / 1e9

    bench_sparse_mla.run(save_path="." if args.o else None, print_data=True)


def main():
    parser = get_parser(kernel_name="Sparse MLA Benchmark")
    parser.add_argument(
        "--num_seqs",
        type=int,
        nargs="+",
        default=[1, 8, 64, 256],
        help="sequences in the launch; every value is benchmarked",
    )
    parser.add_argument(
        "--num_tokens",
        type=int,
        nargs="+",
        default=[1],
        help="query tokens per sequence. 1 is a decode step, more is prefill; "
        "every value is benchmarked against every --num_seqs",
    )
    parser.add_argument("--num_heads", type=int, default=16, help="q heads (TP4=16)")
    parser.add_argument("--context", type=int, default=8192, help="context length")
    parser.add_argument("--topk", type=int, default=2048, help="indexer top-k")
    parser.add_argument(
        "--qk_rope_head_dim",
        type=int,
        default=QK_ROPE_HEAD_DIM,
        help="appended rope width; 0 is the rope-free geometry",
    )
    parser.add_argument(
        "--has_invalid",
        action="store_true",
        help="pass the indices as a [C, topk] table padded with -1",
    )
    parser.add_argument(
        "--no_flush_l2",
        action="store_true",
        help="skip the cache flush between iterations, so the gather runs warm",
    )
    parser.add_argument(
        "-o", action="store_true", help="Write performance results to CSV file"
    )
    override_parser_action(
        parser, action="--metric", choices=["time", "bandwidth"], default="time"
    )
    args = parser.parse_args()
    over = [t for t in args.num_tokens if t > args.context]
    if over:
        raise SystemExit(
            f"--num_tokens {over} exceeds --context {args.context}: a sequence "
            "cannot prefill more tokens than its context holds"
        )
    if arch_info.get_arch() not in SUPPORTED_ARCHS:
        raise SystemExit(f"sparse_mla_fwd does not support {arch_info.get_arch()}")
    run_benchmark(args)


if __name__ == "__main__":
    main()
