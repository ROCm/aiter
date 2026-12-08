# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Timing of ``FlyQuickRsAg`` (Lamport row-block reduce-scatter and
all-gather) against the stock collectives, on the same inputs.

Operations (``--operation``):

* ``rs``: reduce-scatter of a ``[T, H]`` bf16 partial into ``[T/W, H]``.
* ``ag``: all-gather of a ``[T/W, H]`` block into ``[T, H]``.
* ``rs_ag``: a reduce-scatter and then an all-gather of its result, the pair
  a sequence-parallel layer runs. Its reference is the all-reduce of the same
  ``[T, H]``, the lower bound for the pair. That is the #8509 Lamport mesh, on
  the same codec where it has one.

Candidates:

* ``rccl``: ``dist.reduce_scatter_tensor`` / ``all_gather_into_tensor``.
* ``fly_<level>``: ``FlyQuickRsAg`` at each level of ``--level``. ``RAW``
  is an all-gather level only: it gathers the bf16 shard's bytes.
* ``fly_ar_<codec>`` (``rs_ag`` only): ``FlyQuickAllReduce`` mesh, Lamport.

Method: the rules of ``flydsl_allreduce_bench`` (see its docstring). Every
candidate runs on the same input in every rank process. Each is captured into
a CUDA graph of ``GRAPH_INNER`` back-to-back calls, and the replays are timed
in rotated order. A candidate's time is the median of its rounds on a rank,
and the maximum over ranks. The output is graded on a replay into a
NaN-filled buffer, as SQNR against the fp32 sum (rs, rs_ag) or the exact
concatenation (ag).

With ``--eager``, each candidate is also timed as eager calls, the way an
eager sequence-parallel layer calls it: per round, an aligning call and then
``EAGER_CALLS`` back-to-back calls between two CUDA events, host overhead
included. Reported as ``<name> eager us``, same median and maximum.

Busbw is ``(W-1)/W * S / t`` for ``rs`` and ``ag``, where ``S`` is the full
tensor's bytes; the pair moves twice that.
"""

import argparse
import itertools
import math
import os
import sys
from multiprocessing import get_context

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _path in (_REPO_ROOT, _HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import flydsl_allreduce_bench as fab  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import aiter  # noqa: E402
from aiter.dist.utils import (  # noqa: E402
    get_distributed_init_method,
    get_ip,
    get_open_port,
)

OPERATIONS = ("rs", "ag", "rs_ag")
LEVELS = ("FP", "INT8", "INT6", "INT4", "RAW")
# The #8509 mesh codec of each level, for the all-reduce reference.
AR_CODEC = {"FP": "fp16", "INT6": "int6", "INT4": "int4"}
# (tokens, hidden): sglang Inkling-2-Small SP prefill, aiter#7444's hidden
# 2560, and a few decode-sized blocks.
DEFAULT_SHAPES = (
    (64, 4608),
    (512, 4608),
    (2048, 4608),
    (4096, 4608),
    (8192, 4608),
    (16384, 4608),
    (1640, 2560),
    (4096, 2560),
    (16384, 2560),
)
SPAWN_TIMEOUT_S = 3600
# Back-to-back eager calls per timed sample (``--eager``).
EAGER_CALLS = 100


def _sqnr_db(out, ref):
    ref = ref.float()
    noise = (out.float() - ref).pow(2).sum()
    if noise == 0:
        return math.inf
    return float(10 * torch.log10(ref.pow(2).sum() / noise))


def _time_eager(thunks, group, *, rounds, calls=EAGER_CALLS):
    """Microseconds per eager call of each thunk on this rank: per round, in
    rotated order, a barrier, one aligning call, then *calls* calls between
    two events; the median of the rounds."""
    import statistics

    import torch.distributed as dist

    names = list(thunks)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = {n: [] for n in names}
    for r in range(rounds):
        k = r % len(names)
        for name in names[k:] + names[:k]:
            fn = thunks[name]
            torch.cuda.synchronize()
            dist.barrier(group=group)
            fn()
            start.record()
            for _ in range(calls):
                fn()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1e3 / calls)
    return {n: statistics.median(v) for n, v in samples.items()}


def _worker(*, rank, tp, init_method, shapes, operations, levels, reps, rounds, eager):
    import torch.distributed as dist

    from aiter.ops.flydsl import quick_rs_ag as m
    from aiter.ops.flydsl.quick_allreduce import FlyQuickAllReduce

    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=init_method,
        world_size=tp,
        rank=rank,
        device_id=device,
    )
    gloo = dist.new_group(backend="gloo")
    level_of = {"FP": m.FP, "INT8": m.INT8, "INT6": m.INT6, "INT4": m.INT4}
    max_bytes = max(t * h for t, h in shapes) * 2
    rsag = {
        lv: m.FlyQuickRsAg(gloo, max_bytes, level=level_of[lv], device=device)
        for lv in levels
        if lv != "RAW"
    }
    # RAW is a per-call all-gather level: it runs on the first engine (or one
    # of its own when it is the only level).
    raw_eng = None
    if "RAW" in levels:
        raw_eng = next(iter(rsag.values()), None) or m.FlyQuickRsAg(
            gloo, max_bytes, level=m.FP, device=device
        )
    ar = {}
    if "rs_ag" in operations:
        for lv in levels:
            codec = AR_CODEC.get(lv)
            if codec is None or codec in ar:
                continue
            ar[codec] = FlyQuickAllReduce(
                group=gloo,
                device=device,
                rank=rank,
                world_size=tp,
                algorithm="mesh",
                rs_codec=codec,
                ag_codec=codec,
                handshake="lamport",
                min_bytes=0,
            )

    rows = []
    stream = torch.cuda.Stream()
    for op, (tokens, hidden) in itertools.product(operations, shapes):
        if tokens % tp:
            continue
        s = tokens // tp
        g = torch.Generator(device="cpu").manual_seed(tokens * 7 + hidden + rank)
        full = torch.randn((tokens, hidden), generator=g).to(torch.bfloat16).to(device)
        # The fp32 sum of every rank's partial, for grading.
        total = full.float().clone()
        dist.all_reduce(total)
        shard = full[rank * s:(rank + 1) * s].contiguous()
        if op == "ag":
            ref = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
            dist.all_gather_into_tensor(ref, shard)
        elif op == "rs":
            ref = total[rank * s:(rank + 1) * s]
        else:
            ref = total

        thunks, outs = {}, {}
        if op == "rs":
            o = torch.empty((s, hidden), dtype=torch.bfloat16, device=device)
            thunks["rccl"] = lambda o=o: dist.reduce_scatter_tensor(o, full)
            outs["rccl"] = o
            for lv, eng in rsag.items():
                o = torch.empty((s, hidden), dtype=torch.bfloat16, device=device)
                thunks[f"fly_{lv}"] = lambda o=o, eng=eng: eng.reduce_scatter(full, o)
                outs[f"fly_{lv}"] = o
        elif op == "ag":
            o = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
            thunks["rccl"] = lambda o=o: dist.all_gather_into_tensor(o, shard)
            outs["rccl"] = o
            for lv, eng in rsag.items():
                o = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
                thunks[f"fly_{lv}"] = lambda o=o, eng=eng: eng.all_gather(shard, o)
                outs[f"fly_{lv}"] = o
            if raw_eng is not None:
                o = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
                thunks["fly_RAW"] = lambda o=o: raw_eng.all_gather(shard, o, level=m.RAW)
                outs["fly_RAW"] = o
        else:
            mid = torch.empty((s, hidden), dtype=torch.bfloat16, device=device)
            o = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)

            def _rccl_pair(o=o, mid=mid):
                dist.reduce_scatter_tensor(mid, full)
                dist.all_gather_into_tensor(o, mid)

            thunks["rccl"] = _rccl_pair
            outs["rccl"] = o
            for lv, eng in rsag.items():
                mid = torch.empty((s, hidden), dtype=torch.bfloat16, device=device)
                o = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)

                def _fly_pair(o=o, mid=mid, eng=eng):
                    eng.reduce_scatter(full, mid)
                    eng.all_gather(mid, o)

                thunks[f"fly_{lv}"] = _fly_pair
                outs[f"fly_{lv}"] = o
            for codec, eng in ar.items():
                o = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)
                thunks[f"fly_ar_{codec}"] = lambda o=o, eng=eng: eng.allreduce(full, o)
                outs[f"fly_ar_{codec}"] = o

        graphs = {}
        for name, fn in thunks.items():
            fn()
            torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, stream=stream):
                for _ in range(fab.GRAPH_INNER):
                    fn()
            torch.cuda.synchronize()
            graphs[name] = gr
        us = fab.time_graphs(graphs, gloo, reps=reps, rounds=rounds)
        for name, gr in graphs.items():
            fab.graded_replay(gr, outs[name], gloo)
        res = {
            name: {"us": us[name], "sqnr_db": _sqnr_db(outs[name], ref)}
            for name in graphs
        }
        if eager:
            for name, e_us in _time_eager(thunks, gloo, rounds=rounds).items():
                res[name]["eager_us"] = e_us
        rows.append(dict(op=op, tokens=tokens, hidden=hidden, res=res))
        del graphs
    engines = list(rsag.values()) + list(ar.values())
    if raw_eng is not None and raw_eng not in engines:
        engines.append(raw_eng)
    for eng in engines:
        eng.close()
    dist.destroy_process_group()
    return rows


def _spawn(tp, **kw):
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    pool = get_context("spawn").Pool(processes=tp)
    try:
        futs = [
            pool.apply_async(
                _worker, kwds=dict(rank=r, tp=tp, init_method=init_method, **kw)
            )
            for r in range(tp)
        ]
        return [f.get(timeout=SPAWN_TIMEOUT_S) for f in futs]
    finally:
        pool.terminate()
        pool.join()


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description=__doc__.split("\n\n")[0],
    )
    ap.add_argument("--tp", type=int, nargs="+", default=[8])
    ap.add_argument("--operation", nargs="+", default=list(OPERATIONS), choices=OPERATIONS)
    ap.add_argument("--level", nargs="+", default=list(LEVELS), choices=LEVELS)
    ap.add_argument(
        "-s",
        "--mnk",
        nargs="*",
        default=None,
        help="(tokens, hidden) pairs, e.g. -s 4096,4608 2048,2560",
    )
    ap.add_argument("--reps", type=int, default=fab.DEFAULT_REPS)
    ap.add_argument("--rounds", type=int, default=fab.DEFAULT_ROUNDS)
    ap.add_argument("--eager", action="store_true", help="also time eager calls")
    args = ap.parse_args()
    shapes = (
        DEFAULT_SHAPES
        if args.mnk is None
        else tuple(tuple(int(v) for v in x.split(",")) for x in args.mnk)
    )
    for tp in args.tp:
        per_rank = _spawn(
            tp,
            shapes=shapes,
            operations=args.operation,
            levels=args.level,
            reps=args.reps,
            rounds=args.rounds,
            eager=args.eager,
        )
        for op in args.operation:
            table = []
            for i, row in enumerate(per_rank[0]):
                if row["op"] != op:
                    continue
                full_bytes = row["tokens"] * row["hidden"] * 2
                moved = (tp - 1) / tp * full_bytes * (2 if op == "rs_ag" else 1)
                out = {"tp": tp, "tokens": row["tokens"], "hidden": row["hidden"],
                       "MiB": round(full_bytes / 2**20, 2)}
                base = None
                for name in row["res"]:
                    us = max(r[i]["res"][name]["us"] for r in per_rank)
                    sq = min(r[i]["res"][name]["sqnr_db"] for r in per_rank)
                    out[f"{name} us"] = round(us, 1)
                    out[f"{name} GB/s"] = round(moved / us / 1e3, 1)
                    out[f"{name} SQNR dB"] = round(sq, 1) if math.isfinite(sq) else "exact"
                    if "eager_us" in row["res"][name]:
                        out[f"{name} eager us"] = round(
                            max(r[i]["res"][name]["eager_us"] for r in per_rank), 1
                        )
                    if name == "rccl":
                        base = us
                    elif base:
                        out[f"{name} vs rccl"] = round(base / us, 2)
                table.append(out)
            aiter.logger.info(
                "FlyQuickRsAg %s, tp=%d (markdown):\n%s",
                op,
                tp,
                pd.DataFrame(table).to_markdown(index=False),
            )


if __name__ == "__main__":
    main()
