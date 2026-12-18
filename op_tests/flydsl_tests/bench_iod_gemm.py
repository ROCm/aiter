# SPDX-License-Identifier: MIT
"""Compare gfx1250 DSv4 MX32 IOD placement with the tuned FlyDSL kernels.

Run from the repository root on an idle SPX + NPS1 GPU:
    python op_tests/flydsl_tests/bench_iod_gemm.py --rounds 80 --csv results.csv
Set AITER_FLYDSL_AOT_CACHE to 0 or 1 in separate processes. Each timing
covers one graph replay. The cold arm reads 512 MiB before the start event;
this applies cache pressure but does not guarantee all lines are evicted.
Packing, probing and compilation are excluded. Retuned rows also change
the kernel configuration; these are end-to-end kernel speedups.
"""

import argparse
import csv
import sys
from contextlib import nullcontext
from statistics import median

import torch

from aiter import dtypes
from aiter.ops.flydsl.iod_gemm import kernel_for, place
from aiter.ops.flydsl.mxfp8_bpreshuffle_gemm_gfx1250 import (
    run_gemm_a8w8_mxfp8_32_bpreshuffle_gfx1250 as gemm,
)
from aiter.ops.shuffle import shuffle_mxfp8_bpreshuffle_scale, shuffle_weight


def inputs(n, k):
    return (
        torch.randn(n, k, device="cuda", dtype=torch.bfloat16).to(dtypes.fp8),
        torch.randint(122, 128, (n, k // 32), device="cuda", dtype=torch.uint8).view(
            dtypes.fp8_e8m0
        ),
    )


def measure(graphs, rounds, junk):
    samples = [[[], []], [[], []]]
    # Each block of four rounds balances the order of both the cache
    # conditions and the two kernels, with a single host wait per block.
    events = [torch.cuda.Event(enable_timing=True) for _ in range(32)]
    for event in events:
        event.record()
    for graph in graphs:
        for _ in range(5):
            graph.replay()
    torch.cuda.synchronize()
    for start in range(0, rounds, 4):
        batch = []
        for r in range(start, start + 4):
            for cold in ((r // 2) % 2, 1 - (r // 2) % 2):
                for i in (r % 2, 1 - r % 2):
                    graph = graphs[i]
                    begin, end = events[2 * len(batch) : 2 * len(batch) + 2]
                    graph.replay()
                    graph.replay()
                    if cold:
                        junk.sum(dtype=torch.int64)
                    begin.record()
                    graph.replay()
                    end.record()
                    batch.append((cold, i, begin, end))
        events[-1].synchronize()
        for cold, i, begin, end in batch:
            samples[cold][i].append(1000 * begin.elapsed_time(end))
    return samples


def bench(m, n, k, b, packed, ws, name, rounds, output, junk):
    x, xs = inputs(m, k)
    graphs = []
    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    candidate = kernel_for(m, n, k, name)
    for w, tag in ((b, name), (packed, candidate)):
        out.fill_(float("nan"))
        gemm(x, w, xs, ws, out, tag)
        if w is b:
            ref = out.clone()
            assert torch.isfinite(ref).all()
        else:
            assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), (
                m,
                n,
                tag,
                "eager",
            )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            gemm(x, w, xs, ws, out, tag)
        out.fill_(float("nan"))
        g.replay()
        assert torch.equal(out.view(torch.int16), ref.view(torch.int16)), (
            m,
            n,
            tag,
            "graph",
        )
        graphs.append(g)
    for state, samples in zip(("hot", "cold"), measure(graphs, rounds, junk)):
        a, c = map(median, samples)
        wins = sum(i > j for i, j in zip(*samples))
        print(
            f"{m},{n},{k},{state},{a:.4f},{c:.4f},{100*(a/c-1):.2f},{wins}/{rounds},"
            f"{candidate != name},{candidate},{name},{packed.phases:#x}",
            flush=True,
            file=output,
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=80)
    p.add_argument("--mn", nargs="+")
    p.add_argument("--csv", type=argparse.FileType("w"))
    args = p.parse_args()
    if args.rounds <= 0 or args.rounds % 4:
        p.error("--rounds must be a positive multiple of four")
    torch.manual_seed(731)
    weights = {}
    out = args.csv or nullcontext(sys.stdout)
    with open(
        "aiter/configs/model_configs/dsv4_a8w8_mxfp8_bpreshuffle_tuned_gemm.csv"
    ) as f, torch.cuda.stream(torch.cuda.Stream()), out as output:
        junk = torch.ones(512 << 20, dtype=torch.uint8, device="cuda")
        junk.sum(dtype=torch.int64)
        print(
            "M,N,K,Cache,Main_us,IOD_us,Speedup_pct,Wins,Retuned,Kernel,MainKernel,PhaseMask",
            file=output,
        )
        for row in csv.DictReader(f):
            if row["gfx"] != "gfx1250" or row["w_scale_block"] != "1x32":
                continue
            m, n, k = (int(row[d]) for d in "MNK")
            if args.mn and f"{m},{n}" not in args.mn:
                continue
            if (n, k) not in weights:
                b, ws = inputs(n, k)
                b = shuffle_weight(b, layout=(16, 16))
                weights[n, k] = b, place(b), shuffle_mxfp8_bpreshuffle_scale(ws)
            bench(m, n, k, *weights[n, k], row["kernelName"], args.rounds, output, junk)


if __name__ == "__main__":
    main()
