#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Graph-replay benchmark for MXFP4 MoE pre-GEMM plumbing.

Copy this identical harness to both pinned checkouts. --arm main uses the
fused helper for existing H4096 routes and generic sort/quant for H2560.
--arm candidate uses the fused helper for all supported routes, with the
same sorted-scale output contract.
--arm diagnostic compares variants within one build; it is not revision A/B.
CSV summaries have a JSON sidecar containing every timing sample and metadata.
No end-to-end model speedup is inferred from these operator measurements.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

import torch

import aiter
from aiter import dtypes
from aiter.fused_moe import (
    _FUSED_DECODE_SORT_QUANT_ROUTES,
    _USE_CK_MOE_SORTING,
    _USE_FLYDSL_MOE_SORTING,
    moe_sorting,
)
from aiter.ops.quant import (
    fused_dynamic_mxfp4_quant_moe_sort,
    mxfp4_moe_sort_fwd,
    per_1x32_f4_quant,
)
from aiter.ops.shuffle import shuffle_scale

DEVICE = "cuda"
BLOCK_M = 32
TOKENS = [1, 2, 4, 8, 16, 32, 64, 128]
PROTOCOL_SHAPES = {(512, 10, 4096), (513, 11, 4096), (513, 11, 2560)}


def time_graph(fn, iters: int, warmup: int, reps: int) -> list[float]:
    """Capture fn once and retain every per-replay latency sample in us."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    samples = []
    for _ in range(reps):
        for _ in range(warmup):
            graph.replay()
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / iters * 1000.0)
    return samples


def make_inputs(tokens: int, experts: int, topk: int, model_dim: int):
    """Use deterministic unique routed experts and pin the shared-expert slot."""
    torch.manual_seed(1000 + tokens)
    hidden = torch.randn((tokens, model_dim), dtype=dtypes.bf16, device=DEVICE)
    shared = experts == 513
    routed_topk = topk - 1 if shared else topk
    ids = torch.stack(
        [
            torch.randperm(512, dtype=dtypes.i32, device=DEVICE)[:routed_topk]
            for _ in range(tokens)
        ]
    )
    weights = torch.rand((tokens, routed_topk), dtype=dtypes.fp32, device=DEVICE)
    if shared:
        ids = torch.cat(
            (ids, torch.full((tokens, 1), 512, dtype=dtypes.i32, device=DEVICE)),
            dim=1,
        )
        weights = torch.cat(
            (weights, torch.ones((tokens, 1), dtype=dtypes.fp32, device=DEVICE)),
            dim=1,
        )
    return hidden, ids, weights


def supported_shapes():
    # Before this PR, upstream keys are (E, topk), always with H4096.
    return {
        tuple(route) if len(route) == 3 else (*route, 4096)
        for route in _FUSED_DECODE_SORT_QUANT_ROUTES
    }


def select_shapes(routes, model_dims, arm):
    shapes = PROTOCOL_SHAPES if arm in ("main", "candidate") else supported_shapes()
    selected = sorted(
        (e, k, h)
        for e, k, h in shapes
        if (routes is None or (e, k) in routes)
        and (model_dims is None or h in model_dims)
    )
    if not selected:
        raise ValueError("filters select no protocol shape")
    if arm == "candidate" and not set(selected) <= supported_shapes():
        raise ValueError("candidate build does not instantiate every requested shape")
    return selected


def bench_sort_quant_latency(tokens, experts, topk, model_dim, args):
    hidden, topk_ids, topk_weights = make_inputs(tokens, experts, topk, model_dim)
    ref_quant, _ = per_1x32_f4_quant(hidden)

    def baseline_sort():
        return moe_sorting(
            topk_ids, topk_weights, experts, model_dim, dtypes.bf16, BLOCK_M
        )

    def baseline_sort_quant():
        ids, weights, _, valid, _ = baseline_sort()
        return fused_dynamic_mxfp4_quant_moe_sort(
            hidden,
            sorted_ids=ids,
            num_valid_ids=valid,
            token_num=tokens,
            topk=topk,
            block_size=BLOCK_M,
            sorted_weights=weights,
            num_experts_upper_bound=experts,
        )

    base_quant, _ = baseline_sort_quant()
    torch.testing.assert_close(
        base_quant.view(torch.uint8), ref_quant.view(torch.uint8), rtol=0, atol=0
    )
    variants = {"sort_quant_sorted_scale": baseline_sort_quant}
    if (experts, topk, model_dim) in supported_shapes():
        pairs = tokens * topk
        capacity = ((pairs + min(experts, pairs) * 31 + 31) // 32) * 32
        ids = torch.empty(capacity, dtype=dtypes.i32, device=DEVICE)
        weights = torch.empty(capacity, dtype=dtypes.fp32, device=DEVICE)
        expert_ids = torch.empty(capacity // 32, dtype=dtypes.i32, device=DEVICE)
        valid = torch.empty(2, dtype=dtypes.i32, device=DEVICE)
        moe = torch.full((tokens, model_dim), 77, dtype=dtypes.bf16, device=DEVICE)
        quant = torch.empty((tokens, model_dim // 2), dtype=dtypes.fp4x2, device=DEVICE)
        scale = torch.empty(
            (tokens, model_dim // 32), dtype=dtypes.fp8_e8m0, device=DEVICE
        )

        def fused():
            aiter.mxfp4_moe_sort_quant_fwd(
                hidden,
                topk_ids,
                topk_weights,
                ids,
                weights,
                expert_ids,
                valid,
                moe,
                quant,
                scale,
                experts,
            )

        def fused_sorted_scale():
            fused()
            return mxfp4_moe_sort_fwd(scale, ids, valid, tokens, model_dim)

        expanded = fused_sorted_scale()
        ref_quant, ref_scale = per_1x32_f4_quant(hidden)
        torch.testing.assert_close(
            quant.view(torch.uint8), ref_quant.view(torch.uint8), rtol=0, atol=0
        )
        torch.testing.assert_close(
            scale.view(torch.uint8), ref_scale.view(torch.uint8), rtol=0, atol=0
        )
        assert torch.all(moe == 0)
        _, generic_scale = fused_dynamic_mxfp4_quant_moe_sort(
            hidden,
            sorted_ids=ids,
            num_valid_ids=valid,
            token_num=tokens,
            topk=topk,
            block_size=BLOCK_M,
            sorted_weights=weights,
            num_experts_upper_bound=experts,
        )
        # Padding scales are undefined in the generic path; validate only
        # real routes, then check them against the Torch per-token reference.
        valid_rows = valid[0].item()
        token_ids = ids[:valid_rows] & 0xFFFFFF
        real_rows = token_ids < tokens
        row_mask = torch.zeros(
            (ids.numel(), model_dim // 32), dtype=torch.uint8, device=DEVICE
        )
        row_mask[:valid_rows] = real_rows[:, None].to(torch.uint8)
        mask = shuffle_scale(row_mask).flatten()[: expanded.numel()].bool()
        assert mask.sum().item() == real_rows.sum().item() * (model_dim // 32)
        expanded_bytes = expanded.view(torch.uint8).flatten()
        generic_bytes = generic_scale.view(torch.uint8).flatten()
        torch.testing.assert_close(
            expanded_bytes[mask], generic_bytes[mask], rtol=0, atol=0
        )
        row_reference = torch.zeros_like(row_mask)
        row_reference[:valid_rows][real_rows] = ref_scale.view(torch.uint8)[
            token_ids[real_rows].long()
        ]
        expected_bytes = shuffle_scale(row_reference).flatten()[: expanded.numel()]
        torch.testing.assert_close(
            expanded_bytes[mask], expected_bytes[mask], rtol=0, atol=0
        )
        if args.arm != "diagnostic":
            variants = {"fused_sort_quant_sorted_scale": fused_sorted_scale}
        else:
            variants.update(
                sort=baseline_sort,
                fused_compact=fused,
                fused_sorted_scale=fused_sorted_scale,
            )
    return {
        name: time_graph(fn, args.iters, args.warmup, args.reps)
        for name, fn in variants.items()
    }


def _git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=Path(aiter.__file__).resolve().parent,
        text=True,
        stderr=subprocess.DEVNULL,
    ).strip()


def metadata(args):
    try:
        head, dirty = _git("rev-parse", "HEAD"), _git("status", "--porcelain")
    except (OSError, subprocess.CalledProcessError):
        head, dirty = None, None
    return {
        "protocol": "mxfp4-sort-quant-graph-v2",
        "arm": args.arm,
        "declared_revision": args.revision,
        "main_revision": args.main_revision,
        "candidate_id": args.candidate_id,
        "observed_source_head": head,
        "source_dirty": dirty,
        "aiter_module": aiter.__file__,
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "torch_version": torch.__version__,
        "hip_version": torch.version.hip,
        "gpu": torch.cuda.get_device_name(0),
        "architecture": torch.cuda.get_device_properties(0).gcnArchName,
        "flydsl_sorting": _USE_FLYDSL_MOE_SORTING,
        "ck_sorting": _USE_CK_MOE_SORTING,
        "command": sys.argv,
        "iters": args.iters,
        "warmup": args.warmup,
        "reps": args.reps,
        "seed": "1000 + tokens",
        "dtype": "bf16",
        "block_m": BLOCK_M,
        "validation": "quant bytes checked; candidate compact and sorted scales checked",
        "scope": "operator plumbing only; model dispatch and model accuracy separate",
    }


def run_benchmark(args):
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    if arch != "gfx950":
        raise ValueError("this protocol requires gfx950 for both arms")
    info = metadata(args)
    if info["observed_source_head"] != args.revision:
        raise ValueError("imported AITER source HEAD does not match --revision")
    if args.arm == "main":
        changed = _git("diff", "--name-only", "HEAD").splitlines()
        allowed = "op_tests/op_benchmarks/hip/bench_mxfp4_moe_sort_quant.py"
        if any(path != allowed for path in changed):
            raise ValueError(
                "main arm contains source changes besides the shared harness"
            )
    results = []
    for experts, topk, model_dim in select_shapes(
        args.routes, args.model_dim, args.arm
    ):
        for tokens in args.tokens:
            samples = bench_sort_quant_latency(tokens, experts, topk, model_dim, args)
            for name, values in samples.items():
                result = {
                    "experts": experts,
                    "topk": topk,
                    "model_dim": model_dim,
                    "tokens": tokens,
                    "variant": name,
                    "median_us": statistics.median(values),
                    "samples_us": values,
                }
                results.append(result)
                print(
                    f"E={experts} topk={topk} H={model_dim} M={tokens} "
                    f"{name}: median {result['median_us']:.3f} us"
                )
    if args.o:
        path = Path(args.o)
        with path.open("w", newline="") as handle:
            columns = ["experts", "topk", "model_dim", "tokens", "variant", "median_us"]
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        Path(str(path) + ".json").write_text(
            json.dumps({"metadata": info, "results": results}, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        print(json.dumps({"metadata": info, "results": results}, indent=2))


def _route(value: str) -> tuple[int, int]:
    experts, topk = value.split(",")
    return int(experts), int(topk)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm", choices=["main", "candidate", "diagnostic"], default="diagnostic"
    )
    parser.add_argument("--revision", required=True, help="full build revision")
    parser.add_argument(
        "--main-revision", required=True, help="pinned upstream main SHA"
    )
    parser.add_argument("--candidate-id", help="candidate commit or patch SHA256")
    parser.add_argument("-t", "--tokens", type=int, nargs="+", default=TOKENS)
    parser.add_argument("--routes", type=_route, nargs="+", metavar="E,TOPK")
    parser.add_argument("--model-dim", type=int, nargs="+")
    parser.add_argument("--iters", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument(
        "--reps", type=int, default=7, help="retain all reps; report median"
    )
    parser.add_argument("-o", help="CSV output; raw samples/metadata in FILE.json")
    args = parser.parse_args()
    for name in ("revision", "main_revision"):
        value = getattr(args, name)
        if len(value) != 40 or any(c not in "0123456789abcdef" for c in value.lower()):
            parser.error(f"--{name.replace('_', '-')} must be a full commit SHA")
    if min(args.iters, args.reps) <= 0 or args.warmup < 0:
        parser.error("iters/reps must be positive; warmup must be nonnegative")
    if any(not 1 <= tokens <= 128 for tokens in args.tokens):
        parser.error("token counts must be in [1, 128]")
    if args.arm == "candidate" and not args.candidate_id:
        parser.error("--candidate-id is required for the candidate arm")
    if args.arm == "main" and args.revision != args.main_revision:
        parser.error("the main arm must use the pinned main revision")
    return args


if __name__ == "__main__":
    run_benchmark(parse_args())
