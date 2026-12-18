# SPDX-License-Identifier: MIT
"""Warm-graph packed FP8 sparse MLA latency for K3.1 Pro TP4 shapes on A0."""

import json
import statistics

import torch

from aiter.ops.triton.attention.sparse_mla import (
    is_gfx1250_strict_fp8_dsv32_mla_supported,
    sparse_mla_fwd,
)

HEADS = 24
CONTEXT = 8192
CALLS_PER_GRAPH = 10
SAMPLES = 21
CASES = (
    # phase, query rows, active requests, attended slots per query
    ("decode", 1, 1, 512),
    ("decode", 1, 1, 2048),
    ("decode", 8, 8, 2048),
    ("decode", 32, 32, 512),
    ("decode", 32, 32, 2048),
    ("decode", 128, 128, 2048),
    ("prefill", 256, 1, 2048),
    ("prefill", 1024, 1, 2048),
    ("prefill", 4096, 4, 2048),
)


def bench(phase, rows, requests, selected):
    device = "cuda"
    q = torch.randn((rows, HEADS, 576), device=device, dtype=torch.bfloat16)
    out = torch.empty((rows, HEADS, 512), device=device, dtype=torch.bfloat16)
    # Each request owns distinct physical slots. Its query rows share a KV pool.
    # One packed slot per block matches the shape seen by the operator in vLLM.
    context = selected if selected < 2048 else CONTEXT
    kv = torch.empty((requests * context, 1, 656), device=device, dtype=torch.uint8)
    kv[..., :512].random_(0, 127)  # finite, positive E4M3FN codes
    kv[..., 512:528].view(torch.float32).fill_(1 / 128)
    kv[..., 528:].view(torch.bfloat16).normal_()
    rng = torch.Generator().manual_seed(7)
    if selected == context:
        ids = torch.arange(context, dtype=torch.int32).expand(rows, -1)
    else:
        ids = torch.stack(
            [torch.randperm(context, generator=rng)[:selected] for _ in range(rows)]
        ).to(torch.int32)
    offsets = torch.arange(rows, dtype=torch.int32) // (rows // requests) * context
    indices = (ids + offsets[:, None]).flatten().to(device)
    indptr = torch.arange(rows + 1, device=device, dtype=torch.int32) * selected

    def call():
        sparse_mla_fwd(q, kv, indptr, indices, 576**-0.5, out=out)

    for _ in range(5):
        call()
    torch.cuda.synchronize()
    if not torch.isfinite(out).all().item():
        raise RuntimeError("sparse MLA returned non-finite output")

    # Measure the complete GPU operator, including the split-K merge when used,
    # without including CPU dispatch, capture, or CSR construction.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(CALLS_PER_GRAPH):
            call()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(SAMPLES):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / CALLS_PER_GRAPH)
    deciles = statistics.quantiles(samples, n=10)
    return {
        "phase": phase,
        "rows": rows,
        "requests": requests,
        "attended_slots": selected,
        "kv_slots_per_request": context,
        "median_us": round(statistics.median(samples), 2),
        "p10_us": round(deciles[0], 2),
        "p90_us": round(deciles[-1], 2),
    }


def main():
    if not torch.cuda.is_available() or not is_gfx1250_strict_fp8_dsv32_mla_supported():
        raise SystemExit("Requires a gfx1250-strict GPU")
    torch.manual_seed(7)
    print(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "runtime_target": torch.cuda.get_device_properties(
                    torch.cuda.current_device()
                ).gcnArchName,
                "hip": torch.version.hip,
                "torch": torch.__version__,
                "heads": HEADS,
                "calls_per_graph": CALLS_PER_GRAPH,
                "samples": SAMPLES,
            }
        ),
        flush=True,
    )
    for case in CASES:
        print(json.dumps(bench(*case)), flush=True)


if __name__ == "__main__":
    main()
