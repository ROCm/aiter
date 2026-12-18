#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Check the ballot top-k against aiter's stable decode top-k, and time both.

Bit-exact: the same 512 indices in the same (ascending) order, and the same
values when values are requested, unsplit and split over 2, 4 and 8
workgroups. Times are CUDA-graph replays, as the server runs decode.

    python op_tests/op_benchmarks/hip/bench_topk_ballot.py

Both paths use AITER's normal JIT. The baseline explicitly excludes ballot
so that a newly routed shape cannot accidentally be compared with itself.
"""

import argparse

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops import topk

K = 512


def check_ballot_arch():
    arch = get_gfx_runtime()
    if arch not in ("gfx942", "gfx950"):
        raise SystemExit(f"Ballot top-k requires gfx942 or gfx950, got {arch}")


def ballot_call(logits, lens, idx, vals, next_n=1, parts=None):
    topk._ballot_decode(logits, next_n, lens, idx, vals, parts=parts)


def aiter_call(logits, lens, idx, vals, next_n=1):
    topk._decode_plane(
        logits,
        next_n,
        lens,
        idx,
        logits.shape[0],
        logits.stride(0),
        logits.stride(1),
        k=idx.shape[1],
        stable=True,
        values=vals,
        max_row_len=None,
        allow_ballot=False,
    )


def indexer_logits(rows, n, gen):
    # sum_h w_h * relu(q_h . k): the shape of the DeepSeek indexer score.
    heads, dim = 32, 128
    out = torch.empty(rows, n, device="cuda")
    keys = torch.randn(n, dim, device="cuda", generator=gen).to(torch.bfloat16)
    for r in range(rows):
        q = torch.randn(heads, dim, device="cuda", generator=gen).to(torch.bfloat16)
        w = torch.rand(heads, device="cuda", generator=gen)
        out[r] = torch.relu((keys @ q.T).float()) @ w
    return out


def make(dist, rows, n, gen):
    shape = (rows, n)
    if dist == "zeros":  # all keys tie, as with the microbench's empty cache
        return torch.zeros(shape, device="cuda")
    if dist == "randn":
        return torch.randn(shape, device="cuda", generator=gen)
    if dist == "one_exp":
        return 1 + torch.rand(shape, device="cuda", generator=gen)
    if dist == "indexer":
        return indexer_logits(rows, n, gen)
    if dist == "ties8":
        return torch.randint(0, 8, shape, device="cuda", generator=gen).float()
    if dist == "ties_top":  # 1000 copies of the max, the rest below
        x = torch.rand(shape, device="cuda", generator=gen)
        pos = torch.randperm(n, device="cuda", generator=gen)[:1000]
        x[:, pos] = 2.0
        return x
    if dist == "half_zero":
        x = torch.randn(shape, device="cuda", generator=gen).abs()
        x[:, ::2] = 0
        return x
    if dist == "ascending":
        return torch.linspace(-5, 5, n, device="cuda").expand(rows, n).contiguous()
    if dist == "descending":
        return torch.linspace(5, -5, n, device="cuda").expand(rows, n).contiguous()
    if dist == "recent_hot":  # higher scores at the end of the row, like recency
        x = torch.randn(shape, device="cuda", generator=gen)
        return x + torch.linspace(0, 6, n, device="cuda")
    if dist == "specials":
        x = torch.randn(shape, device="cuda", generator=gen)
        m = torch.rand(shape, device="cuda", generator=gen)
        x[m < 0.01] = float("inf")
        x[(m >= 0.01) & (m < 0.02)] = float("-inf")
        x[(m >= 0.02) & (m < 0.03)] = 0.0
        x[(m >= 0.03) & (m < 0.04)] = -0.0
        x[(m >= 0.04) & (m < 0.045)] = float("nan")
        return x
    raise ValueError(dist)


def check(dist, rows, n, lens_kind, next_n, with_values, gen):
    logits = make(dist, rows, n, gen)
    seqs = rows // next_n
    if lens_kind == "full":
        lens = torch.full((seqs,), n, device="cuda", dtype=torch.int32)
    else:  # ragged, including rows at or below k
        lo = max(next_n, K // 2)
        lens = torch.randint(
            lo, n + 1, (seqs,), device="cuda", generator=gen, dtype=torch.int32
        )
        lens[0] = K
        if seqs > 1:
            lens[1] = K + 1
    ref_i = torch.full((rows, K), -7, device="cuda", dtype=torch.int32)
    got_i = torch.full((rows, K), -7, device="cuda", dtype=torch.int32)
    ref_v = torch.zeros(rows, K, device="cuda") if with_values else None
    got_v = torch.zeros(rows, K, device="cuda") if with_values else None
    aiter_call(logits, lens, ref_i, ref_v, next_n)
    ok = True
    for parts in (1, 2, 4, 8):
        got_i.fill_(-7)
        if got_v is not None:
            got_v.zero_()
        ballot_call(logits, lens, got_i, got_v, next_n, parts)
        torch.cuda.synchronize()
        same = torch.equal(ref_i, got_i)
        if with_values:
            same = same and torch.equal(
                ref_v.view(torch.int32), got_v.view(torch.int32)
            )
        if not same:
            bad = (ref_i != got_i).any(1).nonzero().flatten().tolist()
            r = bad[0] if bad else 0
            print(
                f"  MISMATCH parts={parts} {dist} rows={rows} n={n} {lens_kind} next_n={next_n} values={with_values} rows {bad[:8]}"
            )
            print("   ref", ref_i[r, :12].tolist(), "...", ref_i[r, -4:].tolist())
            print("   got", got_i[r, :12].tolist(), "...", got_i[r, -4:].tolist())
        ok = ok and same
    return ok


def graph_us(fn, iters=200):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-check", action="store_true")
    ap.add_argument("--widths", default="16384,50000,100000")
    ap.add_argument("--dists", default="zeros,indexer,randn,one_exp,ties8,recent_hot")
    args = ap.parse_args()
    check_ballot_arch()
    gen = torch.Generator(device="cuda")
    gen.manual_seed(0)
    widths = [int(w) for w in args.widths.split(",")]

    if not args.skip_check:
        dists = [
            "zeros",
            "randn",
            "one_exp",
            "indexer",
            "ties8",
            "ties_top",
            "half_zero",
            "ascending",
            "descending",
            "recent_hot",
            "specials",
        ]
        n_ok = n_all = 0
        for n in widths + [600, 4100]:
            for dist in dists:
                for rows, lens_kind, next_n, vals in (
                    (1, "full", 1, False),
                    (8, "full", 1, True),
                    (8, "ragged", 1, False),
                    (8, "ragged", 2, True),
                ):
                    n_all += 1
                    n_ok += check(dist, rows, n, lens_kind, next_n, vals, gen)
        print(
            f"bit-exact against aiter stable top-k, unsplit and 2/4/8 parts: {n_ok}/{n_all}"
        )
        if n_ok != n_all:
            raise SystemExit("Ballot top-k correctness check failed")

    print(
        f"{'dist':<11} {'width':>7} {'rows':>4} {'aiter us':>9} {'ballot us':>9} {'split us':>9} {'parts':>5} {'speedup':>7}"
    )
    for dist in args.dists.split(","):
        for n in widths:
            for rows in (1, 4, 8):
                logits = make(dist, rows, n, gen)
                lens = torch.full((rows,), n, device="cuda", dtype=torch.int32)
                i0 = torch.empty(rows, K, device="cuda", dtype=torch.int32)
                i1 = torch.empty_like(i0)
                i2 = torch.empty_like(i0)
                a = graph_us(lambda x=logits, n=lens, i=i0: aiter_call(x, n, i, None))
                b = graph_us(
                    lambda x=logits, n=lens, i=i1: ballot_call(x, n, i, None, parts=1)
                )
                parts = topk._ballot_parts(rows, n, logits.device.index)
                c = graph_us(lambda x=logits, n=lens, i=i2: ballot_call(x, n, i, None))
                if not torch.equal(i0, i1) or not torch.equal(i0, i2):
                    raise SystemExit(f"Graph mismatch: {dist} width={n} rows={rows}")
                print(
                    f"{dist:<11} {n:>7} {rows:>4} {a:>9.1f} {b:>9.1f} {c:>9.1f} {parts:>5} {a / c:>6.1f}x"
                )


if __name__ == "__main__":
    main()
