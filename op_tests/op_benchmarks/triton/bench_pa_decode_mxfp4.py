# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Benchmark for ``pa_decode_mxfp4_gluon`` (gfx942 MXFP4 sparse PA decode)."""

import argparse

import torch
import triton

from aiter.ops.triton.attention.pa_decode_mxfp4 import (
    HEAD_DIM,
    PAGE_BYTES,
    PAGE_TOKENS,
    pa_decode_mxfp4_gluon,
)
from aiter.ops.triton.utils._triton import arch_info

TOPK_BLOCKS = 16
DEFAULT_SHAPES = [
    (1, 1, 2, 8192),
    (4, 4, 2, 8192),
    (8, 4, 2, 32768),
    (32, 4, 2, 32768),
]


def build_inputs(batch: int, qlen: int, num_kv_heads: int, ctx: int, seed: int = 0):
    """Build GPU inputs for one sparse MXFP4 PA decode shape."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    rows = batch * qlen
    nblk = max(1, (ctx + PAGE_TOKENS - 1) // PAGE_TOKENS)
    pool = max(1, batch * max(nblk, TOPK_BLOCKS))
    perm = torch.randperm(pool, device="cuda", generator=g).view(batch, -1)

    cache = torch.randint(
        0,
        256,
        (pool, 2 * num_kv_heads, PAGE_BYTES),
        dtype=torch.uint8,
        device="cuda",
        generator=g,
    )
    cache[..., PAGE_TOKENS * HEAD_DIM // 2 :] = torch.randint(
        119,
        128,
        (pool, 2 * num_kv_heads, PAGE_TOKENS * 4),
        dtype=torch.uint8,
        device="cuda",
        generator=g,
    )

    r = torch.arange(rows, device="cuda")
    req, qi = r // qlen, r % qlen
    causal = (ctx - qlen + qi + 1).clamp(min=1)
    tail = (causal + PAGE_TOKENS - 1) // PAGE_TOKENS - 1
    max_tail = int(tail.max().item())

    sel = torch.zeros(
        (rows, num_kv_heads, TOPK_BLOCKS), dtype=torch.int64, device="cuda"
    )
    if max_tail == 0:
        sel[:, :, 0] = perm[req, tail].unsqueeze(1).expand(rows, num_kv_heads)
        ctx_lens = (
            causal.unsqueeze(1).expand(rows, num_kv_heads).to(torch.int32).contiguous()
        )
    else:
        cand = torch.arange(max_tail, device="cuda")[None, None, :]
        valid_cand = cand < tail[:, None, None]
        rand_keys = torch.rand(
            (rows, num_kv_heads, max_tail),
            dtype=torch.float32,
            device="cuda",
            generator=g,
        ).masked_fill(~valid_cand, 2.0)
        k_pick = min(TOPK_BLOCKS - 1, max_tail)
        picked = torch.topk(rand_keys, k=k_pick, dim=-1, largest=False).indices
        n_prev = tail.clamp(max=TOPK_BLOCKS - 1)[:, None].expand(rows, num_kv_heads)
        slot_idx = torch.arange(k_pick, device="cuda")[None, None, :]
        valid_slot = slot_idx < n_prev[:, :, None]
        picked_sorted = picked.masked_fill(~valid_slot, max_tail).sort(dim=-1).values
        safe_logical = picked_sorted.clamp(max=perm.shape[1] - 1)
        phys_prev = perm[req[:, None, None], safe_logical]
        sel[:, :, :k_pick] = torch.where(valid_slot, phys_prev, 0)
        phys_tail = perm[req, tail][:, None].expand(rows, num_kv_heads)
        sel.scatter_(2, n_prev[:, :, None], phys_tail[:, :, None])
        rem = causal - tail * PAGE_TOKENS
        ctx_lens = (n_prev * PAGE_TOKENS + rem[:, None]).to(torch.int32).contiguous()

    q = torch.randn(
        (rows, num_kv_heads * 16, HEAD_DIM),
        dtype=torch.bfloat16,
        device="cuda",
        generator=g,
    )
    out = torch.empty_like(q)
    j8 = torch.arange(8, device="cuda")
    hh = torch.arange(num_kv_heads, device="cuda")[None, :, None, None]
    bt16 = (
        ((sel[..., None] * 8 + j8) * num_kv_heads + hh)
        .reshape(rows * num_kv_heads, TOPK_BLOCKS * 8)
        .to(torch.int32)
        .contiguous()
    )
    return (
        out,
        q,
        cache.view(-1, 2 * num_kv_heads, PAGE_TOKENS, 68),
        ctx_lens.view(-1),
        bt16,
    )


def run_benchmark(args):
    shapes = [tuple(s) for s in args.shape] if args.shape else DEFAULT_SHAPES
    unit = {"time": "us", "bandwidth": "TB/s", "throughput": "TFLOP/s"}[args.metric]

    benchmark = triton.testing.Benchmark(
        x_names=["batch", "qlen", "num_kv_heads", "ctx"],
        x_vals=shapes,
        line_arg="provider",
        line_vals=["gluon_mxfp4"],
        line_names=["gluon_mxfp4"],
        styles=[("green", "-")],
        ylabel=unit,
        plot_name=f"pa-decode-mxfp4-{args.metric}",
        args={},
    )

    def _measure(batch, qlen, num_kv_heads, ctx):
        out, q, kv_cache, ctx_lens, bt16 = build_inputs(batch, qlen, num_kv_heads, ctx)
        scale = float(HEAD_DIM) ** -0.5

        def fn():
            return pa_decode_mxfp4_gluon(
                out,
                q,
                kv_cache,
                ctx_lens,
                bt16,
                scale,
                num_kv_heads,
                max_context_partition_num=args.splits,
                partition_size=args.partition_size,
                num_warps=args.num_warps,
            )

        fn()
        torch.cuda.synchronize()
        if args.cudagraph:
            ms = triton.testing.do_bench_cudagraph(fn, rep=args.rep)
        else:
            ms = triton.testing.do_bench(fn, warmup=max(1, args.rep // 4), rep=args.rep)

        if args.metric == "time":
            return ms * 1e3
        total_tokens = int(ctx_lens.sum().item())
        if args.metric == "bandwidth":
            # K+V MXFP4 pages (2 * 68 B/token) + Q read + output write.
            kv_bytes = total_tokens * 2 * (HEAD_DIM // 2 + HEAD_DIM // 32)
            qo_bytes = 2 * q.numel() * q.element_size()
            return (kv_bytes + qo_bytes) / (ms * 1e-3) * 1e-12
        # 2 * 16 Q heads * total_tokens * (QK + PV) * HEAD_DIM FLOPs.
        flops = 2.0 * 16 * total_tokens * 2 * HEAD_DIM
        return flops / (ms * 1e-3) * 1e-12

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        from aiter import logger

        for batch, qlen, num_kv_heads, ctx in shapes:
            val = _measure(batch, qlen, num_kv_heads, ctx)
            logger.info(
                "batch=%d qlen=%d H=%d ctx=%d: %.3f %s",
                batch,
                qlen,
                num_kv_heads,
                ctx,
                val,
                unit,
            )
        return

    @triton.testing.perf_report([benchmark])
    def _bench(batch, qlen, num_kv_heads, ctx, provider):
        return _measure(batch, qlen, num_kv_heads, ctx)

    _bench.run(save_path="." if args.o else None, print_data=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Benchmark pa_decode_mxfp4_gluon on gfx942",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--shape",
        action="append",
        nargs=4,
        type=int,
        metavar=("BATCH", "QLEN", "H_KV", "CTX"),
        default=None,
        help="Shape to benchmark; repeat for multiple shapes.",
    )
    p.add_argument(
        "--metric",
        choices=("time", "bandwidth", "throughput"),
        default="time",
    )
    p.add_argument("--splits", type=int, default=None)
    p.add_argument("--partition-size", type=int, default=None)
    p.add_argument("--num-warps", type=int, default=None)
    p.add_argument("--cudagraph", action="store_true")
    p.add_argument("--rep", type=int, default=100)
    p.add_argument(
        "-o", action="store_true", help="Write results to current directory."
    )
    return p.parse_args(argv)


def main(argv=None):
    if not torch.cuda.is_available():
        raise SystemExit("bench_pa_decode_mxfp4 requires a CUDA/HIP device")
    arch = arch_info.get_arch()
    if arch != "gfx942":
        raise SystemExit(f"bench_pa_decode_mxfp4 requires gfx942, got {arch}")
    run_benchmark(parse_args(argv))


if __name__ == "__main__":
    main()
