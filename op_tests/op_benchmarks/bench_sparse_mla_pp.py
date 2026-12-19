# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Compare gfx950 sparse MLA kernels on identical synthetic H32/D512 inputs."""

import argparse
import importlib
import inspect
import json
import random
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from aiter import logger

FP8 = torch.float8_e4m3fn
SCALE = 512**-0.5
POOLS = {"8MiB": (16384, 2048), "5GiB": (10485760, 2051)}


def random_fp8(shape, gen):
    return (
        0.4 * torch.randn(shape, generator=gen, device="cuda", dtype=torch.float32)
    ).to(FP8)


def make_pool(slots):
    gen = torch.Generator(device="cuda").manual_seed(slots)
    kv = torch.empty((slots, 512), device="cuda", dtype=FP8)
    for tile in kv.split(1 << 20):
        tile.copy_(random_fp8(tile.shape, gen))
    return kv


def make_inputs(kv, queries, keys, mode, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed + queries + len(kv))
    q = random_fp8((queries, 32, 512), gen)
    ids = torch.randint(
        len(kv), (queries, keys), device="cuda", dtype=torch.int32, generator=gen
    )
    if mode == "masked":
        ids = torch.nn.functional.pad(ids, (0, 2176 - keys), value=-1)
    if mode in ("masked", "interleaved"):
        ids[:, ::7] = -1
    elif mode == "tail":
        # Match the valid ID count of the interleaved case without padding.
        ids[:, -((keys + 6) // 7) :] = -1
    return q, ids


def sample_reference(q, kv, ids, rows):
    idx = ids[rows]
    valid = (idx >= 0) & (idx < len(kv))
    values = kv.view(torch.uint8)[idx.clamp(0, len(kv) - 1).long()].view(FP8).float()
    scores = (q[rows].float() @ values.transpose(1, 2)) * SCALE
    scores.masked_fill_(~valid[:, None, :], float("-inf"))
    return scores.softmax(-1).nan_to_num() @ values


def capture(fn, out, rows, ref):
    assert fn() is out
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    out.fill_(float("nan"))
    graph.replay()
    delta = (out[rows].float() - ref).flatten(1).norm(dim=1)
    error = (delta / ref.flatten(1).norm(dim=1).clamp_min(1e-8)).max().item()
    assert error < 0.04 and torch.isfinite(out).all().item(), error
    return graph, error


def measure(graphs, eviction, rounds, seed, warm=False):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    rng = random.Random(seed)
    samples = {name: [] for name in graphs}
    for i in range(rounds + 10):
        order = list(graphs)
        rng.shuffle(order)
        for name in order:
            eviction.fill_(i % 251)
            if warm:
                graphs[name].replay()
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            if i >= 10:
                samples[name].append(start.elapsed_time(end) * 1000)
    return samples


def bench_case(args, kv, q, ids, masked, eviction, seed):
    queries = len(q)
    ptr = torch.arange(queries + 1, device="cuda", dtype=torch.int32) * ids.shape[1]
    rows = sorted({i * (queries - 1) // 15 for i in range(16)})
    ref = sample_reference(q, kv, ids, rows)
    one = torch.ones(1, device="cuda", dtype=torch.float32)
    graphs, errors, outputs = {}, {}, {}
    if args.backend == "hk":
        from aiter.ops.hk_sparse_mla import hk_sparse_mla_fwd

        out = torch.empty_like(q, dtype=torch.bfloat16)
        graph, error = capture(
            lambda: hk_sparse_mla_fwd(q, kv, ids, SCALE, out=out), out, rows, ref
        )
        graphs["hk"], errors["hk"], outputs["hk"] = graph, error, out
    else:
        if args.backend != "pp":
            mla = importlib.import_module("aiter.ops.triton.attention.sparse_mla")
        if args.backend == "base":
            # Measure the merge target's default dispatch, including fallbacks.
            name, target = "sparse_mla_fwd", mla
            splits = ["default"]
        elif args.backend == "gluon":
            name = "_sparse_mla_fwd_gfx950_fp8"
            target = mla
            if (
                masked
                and "has_invalid"
                not in inspect.signature(getattr(target, name)).parameters
            ):
                raise ValueError("The masked Gluon fast path requires AITER PR #9239")
            splits = args.gluon_splits
        else:
            from aiter.ops.asm import mla_pp

            name, target = "_launch_op", mla_pp
            splits = args.pp_splits
        for split in splits:
            if args.backend == "pp":
                if queries > 512 and split not in ("default", "1"):
                    continue
                arm = "pp" if split == "default" else f"pp_{split}"
            elif args.backend == "base":
                arm = "base"
            else:
                arm = f"gluon_{split}"
            out = torch.empty_like(q, dtype=torch.bfloat16)
            split_count = None if split == "default" else int(split)

            def forward(split_count=split_count, out=out):
                if args.backend == "pp":
                    result = mla_pp.try_mla_pp(
                        q,
                        kv,
                        ptr,
                        ids.flatten(),
                        one,
                        one,
                        out,
                        False,
                        SCALE,
                        split_count,
                        decode=args.decode,
                    )
                    if result is None:
                        raise RuntimeError("Unsupported PP benchmark input")
                    return result[0]
                return mla.sparse_mla_fwd(
                    q,
                    kv,
                    ptr,
                    ids.flatten(),
                    SCALE,
                    kv_scale=one,
                    q_scale=one,
                    qk_rope_head_dim=0,
                    dot_precision="fp8",
                    has_invalid=masked,
                    kv_splits=split_count,
                    out=out,
                )[0]

            calls = 0
            original = getattr(target, name)

            def checked(*a, original=original, **kw):
                nonlocal calls
                result = original(*a, **kw)
                calls += args.backend == "pp" or result is not None
                return result

            with patch.object(target, name, checked):
                graph, error = capture(forward, out, rows, ref)
                assert calls >= 2, f"{arm} did not select the expected kernel"
            graphs[arm], errors[arm], outputs[arm] = graph, error, out
    samples = measure(graphs, eviction, args.rounds, seed, args.warm)
    return {
        name: {
            "median_us": median(times),
            "samples_us": times,
            "max_sample_relative_l2": errors[name],
        }
        for name, times in samples.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("pp", "gluon", "hk", "base"), required=True)
    p.add_argument(
        "--queries", type=int, nargs="+", default=[1, 512, 2048, 8192, 16384]
    )
    p.add_argument("--pools", nargs="+", choices=tuple(POOLS), default=list(POOLS))
    p.add_argument(
        "--modes",
        nargs="+",
        choices=("valid", "masked", "interleaved", "tail"),
        default=["valid", "masked"],
    )
    p.add_argument(
        "--decode",
        action="store_true",
        help="Use the PP decode policy without changing the inputs.",
    )
    p.add_argument(
        "--keys",
        type=int,
        choices=(2048, 2051),
        help="Override the pool's default number of IDs before padding.",
    )
    p.add_argument(
        "--warm",
        action="store_true",
        help="Replay once after the 512 MiB write before the timed replay.",
    )
    p.add_argument("--gluon-splits", nargs="+", default=["default", "1", "16", "32"])
    p.add_argument(
        "--pp-splits",
        nargs="+",
        choices=("default", "1", "2", "4", "8", "16", "32"),
        default=["default"],
    )
    p.add_argument("--rounds", type=int, default=21)
    p.add_argument("--seeds", type=int, nargs="+", default=[1501, 2501, 3501])
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not torch.cuda.is_available():
        p.error("A gfx950 GPU is required")
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"):
        p.error("A gfx950 GPU is required")
    if min(args.queries) < 1 or max(args.queries) > 1 << 17 or args.rounds < 1:
        p.error("Use 1 to 131072 queries and a positive number of rounds")
    torch.set_num_threads(1)
    eviction = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    results = []
    for pool in args.pools:
        slots, default_keys = POOLS[pool]
        keys = args.keys or default_keys
        kv = make_pool(slots)
        for mode in args.modes:
            for queries in args.queries:
                for seed in args.seeds:
                    q, ids = make_inputs(kv, queries, keys, mode, seed)
                    arms = bench_case(args, kv, q, ids, mode != "valid", eviction, seed)
                    if not arms:
                        continue
                    results.append(
                        {
                            "pool": pool,
                            "decode": args.decode,
                            "warm": args.warm,
                            "ids_per_query": ids.shape[1],
                            "mode": mode,
                            "queries": queries,
                            "seed": seed,
                            "arms": arms,
                        }
                    )
                    logger.info(
                        "%s %s queries=%d seed=%d latency_us=%s",
                        pool,
                        mode,
                        queries,
                        seed,
                        {a: r["median_us"] for a, r in arms.items()},
                    )
        del kv
        torch.cuda.empty_cache()
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
