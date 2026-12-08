# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL BF16 two-source sparse attention (gfx1250) vs a torch reference and opus.

The DeepSeek V4.1 EP4 shapes: q [T, 64, 512] bf16, a 512-row top-k of a paged
pool plus a 128-row sliding window (decode: a 133-slot ring a token; prefill:
the step's own rows), sink a head.

    python op_tests/test_flydsl_sparse_attn_bf16.py            # correctness + perf
    python op_tests/test_flydsl_sparse_attn_bf16.py --no-perf
"""

import argparse
import functools
import math
import os
import sys

import pandas as pd
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

H, D = 64, 512
POOL = 65536
RING = 133


def make_inputs(T, mode, topk=512, win=128, seed=0, ragged=False, sentinels=False):
    """``mode`` decode: each token's window is 128 rows of its own 133-slot ring;
    prefill: the window is the token's last min(t + 1, win) rows of ``kv``.
    ``ragged`` draws each token's top-k count in [0, topk]; ``sentinels`` puts
    ``-1`` and out-of-pool slots in both lists."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    q = (torch.randn(T, H, D, device=dev, generator=g) * 0.5).bfloat16()
    ukv = (torch.randn(POOL, D, device=dev, generator=g) * 0.5).bfloat16()
    sink = torch.randn(H, device=dev, generator=g) * 0.25
    if ragged:
        counts = torch.randint(0, topk + 1, (T,), device=dev, generator=g)
    else:
        counts = torch.full((T,), topk, device=dev)
    ipp = torch.zeros(T + 1, device=dev, dtype=torch.int32)
    ipp[1:] = counts.cumsum(0).int()
    if topk > 0:
        ixp = torch.cat(
            [
                torch.rand(min(1024, T - r), POOL, device=dev, generator=g)
                .topk(topk, dim=1)
                .indices.int()
                for r in range(0, T, 1024)
            ]
        )
        keep = torch.arange(topk, device=dev)[None, :] < counts[:, None]
        ixp = ixp[keep].contiguous()
    else:
        ixp = torch.empty(0, device=dev, dtype=torch.int32)
    if mode == "decode":
        kv = (torch.randn(T * RING, D, device=dev, generator=g) * 0.5).bfloat16()
        first = torch.randint(0, RING, (T,), device=dev, generator=g)
        lens = torch.full((T,), win, device=dev)
        if ragged:
            lens = torch.randint(0, win + 1, (T,), device=dev, generator=g)
        ipe = torch.zeros(T + 1, device=dev, dtype=torch.int32)
        ipe[1:] = lens.cumsum(0).int()
        tok = torch.repeat_interleave(torch.arange(T, device=dev), lens)
        pos = torch.arange(tok.numel(), device=dev) - ipe[:-1].long()[tok]
        ixe = (tok * RING + (first[tok] + pos) % RING).int()
    else:
        kv = (torch.randn(T, D, device=dev, generator=g) * 0.5).bfloat16()
        lens = torch.arange(1, T + 1, device=dev).clamp(max=win)
        ipe = torch.zeros(T + 1, device=dev, dtype=torch.int32)
        ipe[1:] = lens.cumsum(0).int()
        tok = torch.repeat_interleave(torch.arange(T, device=dev), lens)
        pos = torch.arange(tok.numel(), device=dev) - ipe[:-1].long()[tok]
        ixe = (tok - lens[tok] + 1 + pos).int()
    if sentinels:
        for ix, n in ((ixp, POOL), (ixe, kv.shape[0])):
            if ix.numel():
                hit = torch.rand(ix.numel(), device=dev, generator=g)
                ix[hit < 0.05] = -1
                ix[(hit >= 0.05) & (hit < 0.07)] = n + 3
    return {
        "q": q,
        "unified_kv": ukv,
        "kv_indices_prefix": ixp.contiguous(),
        "kv_indptr_prefix": ipp,
        "kv": kv,
        "kv_indices_extend": ixe.contiguous(),
        "kv_indptr_extend": ipe,
        "attn_sink": sink,
    }


def reference(inp, scale, rows):
    """fp32 torch: invalid slots skipped, the sink in the denominator only."""
    q = inp["q"].float()
    ipp = inp["kv_indptr_prefix"].tolist()
    ipe = inp["kv_indptr_extend"].tolist()
    if inp["attn_sink"] is None:
        snk = torch.full((H, 1), float("-inf"), device=q.device)
    else:
        snk = inp["attn_sink"].float()[:, None]
    out = {}
    for t in rows:
        p = inp["kv_indices_prefix"][ipp[t] : ipp[t + 1]].long()
        e = inp["kv_indices_extend"][ipe[t] : ipe[t + 1]].long()
        p = p[(p >= 0) & (p < inp["unified_kv"].shape[0])]
        e = e[(e >= 0) & (e < inp["kv"].shape[0])]
        k = torch.cat([inp["unified_kv"][p], inp["kv"][e]]).float()
        s = q[t] @ k.t() * scale
        m = torch.maximum(s.amax(1, keepdim=True), snk) if k.shape[0] else snk
        w = torch.exp(s - m)
        den = w.sum(1, keepdim=True) + torch.exp(snk - m)
        out[t] = (w / den) @ k
    return out


def run_fly(inp, scale, out, splits=None):
    from aiter.ops.flydsl.sparse_attn_bf16 import flydsl_sparse_attn_bf16

    return flydsl_sparse_attn_bf16(
        **inp, softmax_scale=scale, out=out, num_kv_splits=splits
    )


def run_opus(inp, scale, out):
    from aiter.ops.pa_sparse_prefill_opus import pa_sparse_prefill_opus

    return pa_sparse_prefill_opus(**inp, softmax_scale=scale, out=out)


def bench_graph(fn, iters=20, reps=10):
    """Median us a call, replayed from a CUDA graph of ``reps`` calls."""
    fn()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(reps):
                fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b) * 1000 / reps)
    times.sort()
    return times[len(times) // 2]


CORRECTNESS = [
    # (mode, T, topk, win, ragged, sentinels, splits)
    ("decode", 1, 512, 128, False, False, None),
    ("decode", 8, 512, 128, False, False, None),
    ("decode", 64, 512, 128, False, False, None),
    ("decode", 512, 512, 128, False, False, None),
    ("decode", 37, 512, 128, True, False, None),
    ("decode", 37, 512, 128, True, True, None),
    ("decode", 5, 300, 128, True, True, 3),
    ("decode", 3, 0, 128, False, False, None),
    ("decode", 3, 512, 0, False, False, None),
    ("decode", 3, 13, 5, False, True, 1),
    ("prefill", 2048, 512, 128, False, False, None),
    ("prefill", 1000, 512, 128, True, True, None),
    ("prefill", 8192, 512, 128, False, False, None),
    ("prefill", 16384, 512, 128, False, False, None),
    # (variant: no sink; 32 splits of a 1-tile token; indptrs not from 0;
    # whole tiles / splits / tokens of invalid slots, 4 splits)
    ("decode", 9, 512, 128, False, False, "nosink"),
    ("decode", 3, 13, 5, False, False, "split32"),
    ("decode", 11, 200, 77, True, True, "offset"),
    ("decode", 4, 300, 128, False, False, "invalid"),
]

PERF = [("decode", t) for t in (1, 8, 64, 512)] + [
    ("prefill", t) for t in (2048, 8192, 16384)
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-perf", action="store_true")
    ap.add_argument("--no-opus", action="store_true")
    ap.add_argument("--check-rows", type=int, default=24)
    args = ap.parse_args()
    if get_gfx_runtime() not in ("gfx1250", "gfx1250-strict"):
        print("skipped: needs gfx1250")
        return 0
    scale = 1 / math.sqrt(D)
    rows_out, failed = [], 0
    for mode, T, topk, win, ragged, sentinels, splits in CORRECTNESS:
        inp = make_inputs(T, mode, topk, win, ragged=ragged, sentinels=sentinels)
        if splits == "nosink":
            inp["attn_sink"] = None
        elif splits == "offset":
            for name in ("prefix", "extend"):
                junk = torch.full((7,), 5, dtype=torch.int32, device="cuda")
                ix = inp[f"kv_indices_{name}"]
                inp[f"kv_indices_{name}"] = torch.cat([junk, ix]).contiguous()
                inp[f"kv_indptr_{name}"] = inp[f"kv_indptr_{name}"] + 7
        elif splits == "invalid":
            # Token 1: no valid prefix slot; token 2: none at all; token 3:
            # out-of-range prefix slots 64..191 (whole tiles, a whole split).
            ipp = inp["kv_indptr_prefix"].tolist()
            ipe = inp["kv_indptr_extend"].tolist()
            ixp, ixe = inp["kv_indices_prefix"], inp["kv_indices_extend"]
            ixp[ipp[1] : ipp[2]] = -1
            ixp[ipp[2] : ipp[3]] = 1 << 30
            ixe[ipe[2] : ipe[3]] = -1
            ixp[ipp[3] + 64 : ipp[3] + 192] = inp["unified_kv"].shape[0]
        label = splits
        if isinstance(splits, str):
            splits = {"split32": 32, "invalid": 4}.get(splits)
        out = torch.full_like(inp["q"], float("nan"))
        run_fly(inp, scale, out, splits)
        torch.cuda.synchronize()
        g = torch.Generator().manual_seed(T)
        rows = sorted(
            set(
                [0, T - 1]
                + torch.randint(0, T, (args.check_rows,), generator=g).tolist()
            )
        )
        ref = reference(inp, scale, rows)
        err = max((out[t].float() - ref[t]).abs().max().item() for t in rows)
        ok = err < 2e-2 and not torch.isnan(out).any().item()
        failed += not ok
        rows_out.append(
            {
                "mode": mode,
                "T": T,
                "topk": topk,
                "win": win,
                "ragged": ragged,
                "sentinels": sentinels,
                "splits": label,
                "max_err": f"{err:.2e}",
                "ok": ok,
            }
        )
    print(pd.DataFrame(rows_out).to_markdown(index=False))

    # The opus entry takes the FlyDSL kernel under AITER_FLYDSL_SPARSE_ATTN=1.
    inp = make_inputs(64, "decode", ragged=True)
    want = run_fly(inp, scale, torch.empty_like(inp["q"]))
    saved = os.environ.get("AITER_FLYDSL_SPARSE_ATTN")
    os.environ["AITER_FLYDSL_SPARSE_ATTN"] = "1"
    try:
        got = run_opus(inp, scale, torch.empty_like(inp["q"]))
    finally:
        if saved is None:
            del os.environ["AITER_FLYDSL_SPARSE_ATTN"]
        else:
            os.environ["AITER_FLYDSL_SPARSE_ATTN"] = saved
    dispatched = torch.equal(got, want)
    failed += not dispatched
    print(
        f"AITER_FLYDSL_SPARSE_ATTN=1 dispatch through pa_sparse_prefill_opus: {dispatched}"
    )

    if not args.no_perf:
        perf = []
        for mode, T in PERF:
            inp = make_inputs(T, mode)
            out = torch.empty_like(inp["q"])
            fly = bench_graph(functools.partial(run_fly, inp, scale, out))
            row = {"mode": mode, "T": T, "flydsl_us": f"{fly:.1f}"}
            if not args.no_opus:
                ref_out = torch.empty_like(inp["q"])
                run_opus(inp, scale, ref_out)
                run_fly(inp, scale, out)
                torch.cuda.synchronize()
                opus = bench_graph(functools.partial(run_opus, inp, scale, ref_out))
                row.update(
                    opus_us=f"{opus:.1f}",
                    fly_vs_opus=f"{(out.float() - ref_out.float()).abs().max().item():.2e}",
                    opus_over_fly=f"{opus / fly:.2f}",
                )
            perf.append(row)
        print(pd.DataFrame(perf).to_markdown(index=False))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
