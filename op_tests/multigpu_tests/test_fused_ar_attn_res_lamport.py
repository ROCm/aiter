# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx1250 Lamport one-shot all-reduce fused with AttnRes, vs all-reduce + Gluon AttnRes.

Cases are the Kimi decode boundaries (hidden 7168, bf16): the all-reduce is the
delta of a prefix (with or without a block write, bf16 or FP8 out), or, after a
block-write layer's attention, the prefix itself. Candidates:
  fused       CustomAllreduce.lamport_fused_ar_attn_res
  car+gluon   custom all-reduce, then attn_res_gluon.attn_res
  rccl+gluon  RCCL all-reduce, then attn_res_gluon.attn_res
Correctness: the all-reduce, prefix and block row bit for bit against
car+gluon; the AttnRes output may differ in the last bit where the fp32 row
sums (another reduction order) round differently. Timing: a CUDA graph of CALLS
calls replayed REPLAYS times; median per rank, slowest rank reported.
"""

import argparse
import statistics
from multiprocessing import Pool, set_start_method

import pandas as pd
import torch
import torch.distributed as dist
from aiter.ops.triton.gluon.attn_res_gluon import attn_res

import aiter
from aiter.dist.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_tp_group,
    graph_capture,
    init_distributed_environment,
    set_custom_all_reduce,
)
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.jit.utils.chip_info import get_gfx

H = 7168
EPS = 1e-6
CALLS = 10
REPLAYS = 20
FP8 = torch.float8_e4m3fn
# name: (prefix, num_blocks, block_write_idx, quant_dtype)
CASES = {
    "delta nb8": (True, 8, -1, None),
    "delta nb4 write fp8": (True, 4, 4, FP8),
    "prefix nb5": (False, 5, -1, None),
}


def make_inputs(tp, rank, T, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s: torch.randn(s, device="cuda", generator=g)
    xs = (r(tp, T, H) * 0.5).bfloat16()
    prefix = r(T, H).bfloat16()
    blocks = r(T, 9, H).bfloat16()
    norm_w = (1 + 0.1 * r(H)).bfloat16()
    qk_w = (0.05 * r(H)).bfloat16()
    out_w = (1 + 0.1 * r(H)).bfloat16()
    # the rank-order fp32 sum, rounded once
    ar = xs.float().cumsum(0)[-1].bfloat16()
    return xs[rank].contiguous(), prefix, blocks, norm_w, qk_w, out_w, ar


def bits_off(a, b):
    a, b = a.contiguous(), b.contiguous()
    v = {1: torch.int8, 2: torch.int16, 4: torch.int32}[a.element_size()]
    return int((a.view(v) != b.view(v)).sum().item())


def unfused(ar, prefix, blocks, w, case):
    has_prefix, nb, widx, qd = case
    d = ar()
    res = attn_res(
        prefix if has_prefix else d,
        d if has_prefix else None,
        blocks,
        w[0],
        w[1],
        w[2],
        nb,
        widx,
        EPS,
        EPS,
        quant_dtype=qd,
    )
    return res, d


def fused(ca, x, prefix, blocks, w, case, ar_out=None):
    has_prefix, nb, widx, qd = case
    return ca.lamport_fused_ar_attn_res(
        x,
        prefix if has_prefix else None,
        blocks,
        w[0],
        w[1],
        w[2],
        nb,
        widx,
        EPS,
        EPS,
        quant_dtype=qd,
        ar_out=ar_out,
    )


def time_graph(fn):
    graph = torch.cuda.CUDAGraph()
    with graph_capture() as gc:
        fn()
        with torch.cuda.graph(graph, stream=gc.stream):
            for _ in range(CALLS):
                fn()
    torch.cuda.synchronize()
    get_tp_group().barrier()
    graph.replay()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(REPLAYS)
    ]
    for start, end in events:
        start.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    us = statistics.median(s.elapsed_time(e) * 1000 / CALLS for s, e in events)
    graph.reset()
    return us


def test_case(ca, tp, rank, T, name, timing):
    case = CASES[name]
    x, prefix, blocks, nw, qw, ow, ar = make_inputs(tp, rank, T, T * 31 + len(name))
    w = (nw, qw, ow)
    assert ca.should_lamport_ar_attn_res(x, case[1])
    p_ref, b_ref = prefix.clone(), blocks.clone()
    ref, d_ref = unfused(lambda: ca.custom_all_reduce(x), p_ref, b_ref, w, case)
    # ar_out filled with NaN, then a finite value: same bits, all finite
    runs = []
    for fill in (float("nan"), 0.5):
        p_got, b_got = prefix.clone(), blocks.clone()
        got, d_got = fused(
            ca, x, p_got, b_got, w, case, ar_out=torch.full_like(x, fill)
        )
        runs.append((got if case[3] is None else got[0], d_got))
    ref_o, got_o = (ref, got) if case[3] is None else (ref[0], got[0])
    row = {"case": name, "T": T}
    row["refill bitdiff"] = bits_off(runs[0][0], got_o) + bits_off(runs[0][1], d_got)
    row["refill bitdiff"] += int((~got_o.float().isfinite()).sum().item())
    row["ar/prefix/block bitdiff"] = (
        bits_off(d_got, d_ref) + bits_off(p_got, p_ref) + bits_off(b_got, b_ref)
    )
    row["ar vs torch bitdiff"] = bits_off(d_got, ar)
    row["out bitdiff"] = bits_off(got_o, ref_o)
    deq = lambda r: r.float() if case[3] is None else r[0].float() * r[1]
    row["out maxdiff"] = (deq(got) - deq(ref)).abs().max().item()
    row["out maxabs"] = deq(ref).abs().max().item()
    if case[3] is not None:
        row["scale bitdiff"] = bits_off(got[1], ref[1])
    if timing:
        buf = x.clone()
        group = get_tp_group().device_group
        rccl = lambda: (dist.all_reduce(buf, group=group), buf)[1]
        row["fused us"] = time_graph(lambda: fused(ca, x, p_got, b_got, w, case))
        row["car+gluon us"] = time_graph(
            lambda: unfused(lambda: ca.custom_all_reduce(x), p_ref, b_ref, w, case)
        )
        row["rccl+gluon us"] = time_graph(lambda: unfused(rccl, p_ref, b_ref, w, case))
    return row


def worker(tp, rank, ts, names, timing, init_method):
    torch.cuda.set_device(rank)
    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=tp, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(tp, 1)
    ca = get_tp_group().device_communicator.ca_comm
    assert ca is not None and not ca.disabled, "custom allreduce is disabled"
    dist.all_reduce(torch.zeros(1, device="cuda"), group=get_tp_group().device_group)
    rows = [test_case(ca, tp, rank, T, n, timing) for n in names for T in ts]
    torch.cuda.synchronize()
    get_tp_group().barrier()
    destroy_model_parallel()
    destroy_distributed_environment()
    return rows


def main():
    if get_gfx() != "gfx1250":
        aiter.logger.warning("lamport fused ar + attn_res needs gfx1250; skipping")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-t", "--tp", type=int, default=4)
    parser.add_argument(
        "-m", type=int, nargs="*", default=[1, 2, 4, 8, 16, 32, 64, 128]
    )
    parser.add_argument("-c", "--case", nargs="*", default=list(CASES))
    parser.add_argument("--no-timing", action="store_true")
    args = parser.parse_args()
    set_start_method("spawn", force=True)
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(processes=args.tp) as pool:
        jobs = [
            pool.apply_async(
                worker,
                (args.tp, r, args.m, args.case, not args.no_timing, init_method),
            )
            for r in range(args.tp)
        ]
        per_rank = [j.get(timeout=1800) for j in jobs]
    rows = []
    for cells in zip(*per_rank):
        row = dict(cells[0])
        for k in row:
            if k not in ("case", "T"):
                row[k] = max(c[k] for c in cells)
        rows.append(row)
    aiter.logger.info(
        "lamport fused ar + attn_res (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3g"),
    )
    bad = [r for r in rows if r["ar/prefix/block bitdiff"] + r["refill bitdiff"] > 0]
    assert not bad, f"all-reduce, prefix or block row off car+gluon: {bad}"


if __name__ == "__main__":
    main()
