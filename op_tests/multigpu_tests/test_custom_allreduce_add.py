# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""tensor_model_parallel_all_reduce_add: the sum over ranks of each rank's x + y
(the MoE shared-expert add), with the bits of all-reducing the materialized sum.

On gfx1250 it takes the Lamport one-shot kernel up to the Lamport size cap
(AITER_CUSTOM_AR_LAMPORT_RMS_MAX_SIZE), else x + y and then all_reduce. On gfx9
(gfx942 / gfx950) it takes the lamport one-shot / two-shot kernel all_reduce
would run for the size, with the add fused into the load
(CudaCommunicator.shouldLamportAllReduceAdd), else x + y and then all_reduce.
Only the production entry points are called. Candidates, with the same output:
  prod_route   tensor_model_parallel_all_reduce_add, whatever it routes to
  add+ar       x + y, then tensor_model_parallel_all_reduce: the route before
               the add was fused
The "lamport" column says whether prod_route takes the fused Lamport kernel.

Correctness: both candidates bit for bit against the rank-order fp32 reference
(two NaNs count as equal). A mixed sequence then interleaves the add with the
other Lamport op on the one shared inbox (gfx1250 the AR + RMSNorm, gfx9 the
plain all-reduce), with sizes that leave the last wave partial, injected
0xffff, fallback calls (past the cap, a broadcast operand, against the fake's
metadata), operands off 16B alignment on the odd ranks only (every rank must
still take the Lamport kernel) and a graph replayed with fresh inputs. gfx9
also runs fp16 with open_fp8_quant, which all_reduce may quantize to fp8: the
bits of x + y then all_reduce with it, within the fp8 error of the reference.
gfx9 fails the run on any mismatch of the fused calls, and on a fallback call
that does not keep the bits of x + y then all_reduce.

Timing: a CUDA graph of CALLS calls is replayed REPLAYS times; median per rank,
slowest rank reported (CALLS = 43, the MoE layers of a DeepSeek-V4.1 step).

Arguments:
  default  one TP, the largest that fits (TP8 on gfx9, TP4 on gfx1250), bf16, the
           default -m / -n sizes: one process group (what CI runs).
  --full   every TP that fits (2/4/8 on gfx9, 2/4 on gfx1250) and bf16 and fp16,
           one process group per (dtype, TP).
  -t / -d given explicitly override the above.
  Example: python3 op_tests/multigpu_tests/test_custom_allreduce_add.py -t 2 4 -d bf16 fp16
"""

import argparse
import os
import statistics
from multiprocessing import Pool, set_start_method

import pandas as pd
import torch
import torch.distributed as dist

import aiter
from aiter.dist.communication_op import (
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_all_reduce_add,
    tensor_model_parallel_fused_allreduce_rmsnorm,
)
from aiter.dist.parallel_state import (
    all_reduce_add_fake,
    destroy_distributed_environment,
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_tp_group,
    graph_capture,
    init_distributed_environment,
    set_custom_all_reduce,
)
from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.test_common import add_multigpu_args, resolve_multigpu_args

GFX9 = ["gfx942", "gfx950"]
SUPPORTED_GFX = GFX9 + ["gfx1250"]
CALLS = 43
REPLAYS = 20
# (m, n) of the mixed sequence: n = 1000 leaves the last wave partial, (1, 8)
# is one pack
MIXED_ADD = [(409, 5120), (3, 1000), (48, 5120), (1, 8), (300, 1000), (8, 5120)]
MIXED_RMS = [(4, 7168), (300, 4096)]
GRAPH_ADD = [(48, 5120), (7, 1000), (288, 5120), (1, 8)]
# gfx9: all inside the lamport ranges at TP2/4/8 (one-shot up to 64KB, two-shot
# up to 1MB in whole 16B packs per rank); 3 x 1000 leaves the one-shot's last
# wave partial, 40 x 1000 the two-shot's, (1, 8) is one pack. MIXED_AR_GFX9 are
# the plain all-reduces interleaved on the same inboxes.
MIXED_ADD_GFX9 = [(3, 1000), (48, 5120), (1, 8), (40, 1000), (64, 7168), (8, 4096)]
MIXED_AR_GFX9 = [(2, 7168), (96, 4096), (5, 1000)]
GRAPH_ADD_GFX9 = [(48, 5120), (7, 1000), (96, 4096), (1, 8)]
# gfx9: the largest message the lamport all-reduce takes (two-shot, TP2), see
# CustomAllreduce::lamportKernel
LAMPORT_GFX9_MAX_BYTES = 2 << 20
# gfx9 fp16 open_fp8_quant: rows of 2048 from the smallest message the fp8 kernel
# takes (128 * 2048 elements, useFp8Quant in custom_all_reduce.cu)
FP8_QUANT_ROWS = [128, 512]


def make_inputs(tp, rank, seed, m, n, dtype, nan=False):
    """This rank's x, y and the reference: the rank-order fp32 sum of each rank's
    x + y rounded to the dtype, rounded once."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    xs = torch.randn((2, tp, m, n), dtype=torch.float32, device="cuda", generator=g)
    xs = xs.to(dtype)
    if nan:
        # 0xffff is the inbox sentinel: it must not hang, its value is NaN
        xs[0, 0].view(torch.int16)[m // 2, n // 3] = -1
    sums = xs[0] + xs[1]
    acc = sums[0].float()
    for r in range(1, tp):
        acc = acc + sums[r].float()
    return xs[0, rank].contiguous(), xs[1, rank].contiguous(), acc.to(dtype)


def offset_view(t):
    """t's values one element into a fresh storage, so off 16B alignment."""
    storage = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
    return storage[1:].view(t.shape).copy_(t)


def bit_mismatch(a, b):
    """Elements whose bits differ; two NaNs count as equal."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return a.numel()
    same = (a.view(torch.int16) == b.view(torch.int16)) | (
        torch.isnan(a) & torch.isnan(b)
    )
    return int((~same).sum().item())


def time_graph(fn):
    """Per-call us of fn: CALLS calls in one graph, median of REPLAYS replays."""
    graph = torch.cuda.CUDAGraph()
    with graph_capture() as gc:
        fn()  # warm up on the capture stream
        with torch.cuda.graph(graph, stream=gc.stream):
            for _ in range(CALLS):
                fn()
    torch.cuda.synchronize()
    get_tp_group().barrier()
    graph.replay()  # align the ranks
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


def make_candidates(x, y):
    return {
        "prod_route": lambda: tensor_model_parallel_all_reduce_add(x, y),
        "add+ar": lambda: tensor_model_parallel_all_reduce(x + y),
    }


def test_case(ca, tp, rank, m, n, dtype):
    x, y, ref = make_inputs(tp, rank, n * 1000 + m, m, n, dtype)
    cands = make_candidates(x, y)
    ret = {"tp": tp, "m": m, "n": n, "KB": m * n * x.element_size() / 1024}
    ret["gfx"] = get_gfx_runtime()
    fused_gfx9 = get_tp_group().device_communicator.shouldLamportAllReduceAdd(x, y)
    ret["lamport"] = ca.should_lamport_ar_add(x, y) or fused_gfx9
    for name, fn in cands.items():
        ret[f"{name} bitdiff"] = bit_mismatch(fn(), ref)
    for name, fn in cands.items():
        ret[f"{name} us"] = time_graph(fn)
    return ret


def check_mixed_sequence(ca, tp, rank, dtype):
    """The add and the AR + RMSNorm interleaved on the one inbox, eager and in a
    graph, plus fallback calls, against the reference bit for bit."""
    worst, calls = 0, 0
    g = torch.Generator(device="cuda").manual_seed(1234)

    def rms(m, n):
        x = torch.randn((m, n), device="cuda", generator=g).to(dtype)
        res = torch.randn((m, n), device="cuda", generator=g).to(dtype)
        w = torch.randn((n,), device="cuda", generator=g).to(dtype)
        assert ca.should_lamport_ar_rms(x, res, w, n), (m, n)
        tensor_model_parallel_fused_allreduce_rmsnorm(x, res, w, 1e-6)

    def add(seed, m, n, nan=False):
        nonlocal worst, calls
        x, y, ref = make_inputs(tp, rank, seed, m, n, dtype, nan=nan)
        assert ca.should_lamport_ar_add(x, y), (m, n)
        worst = max(
            worst, bit_mismatch(tensor_model_parallel_all_reduce_add(x, y), ref)
        )
        calls += 1

    for i, (m, n) in enumerate(MIXED_ADD * 3):
        add(i, m, n, nan=i % 4 == 0)
        if i % 2:
            rms(*MIXED_RMS[i % len(MIXED_RMS)])

    # fallbacks: past the cap, and a broadcast operand (the fake must match)
    m = ca._lamport_max_bytes // (5120 * dtype.itemsize) + 1
    x, y, ref = make_inputs(tp, rank, 77, m, 5120, dtype)
    assert not ca.should_lamport_ar_add(x, y)
    worst = max(worst, bit_mismatch(tensor_model_parallel_all_reduce_add(x, y), ref))
    y1 = y[:1]
    got = tensor_model_parallel_all_reduce_add(x, y1)
    fake = all_reduce_add_fake(x, y1)
    assert got.shape == fake.shape and got.dtype == fake.dtype, (got.shape, fake.shape)
    calls += 2

    # the odd ranks' operands one element into their storage: every rank must
    # still take the Lamport kernel, the odd ones copying them first
    for m, n in MIXED_ADD[:2]:
        x, y, ref = make_inputs(tp, rank, 300 + m, m, n, dtype)
        if rank % 2:
            x, y = offset_view(x), offset_view(y)
        assert ca.should_lamport_ar_add(x, y), (m, n)
        got = tensor_model_parallel_all_reduce_add(x, y)
        worst = max(worst, bit_mismatch(got, ref))
        calls += 1

    ins = [make_inputs(tp, rank, 0, m, n, dtype)[:2] for m, n in GRAPH_ADD]
    if rank % 2:  # unaligned operands inside the graph as well
        ins[0] = tuple(offset_view(t) for t in ins[0])
    graph = torch.cuda.CUDAGraph()
    with graph_capture() as gc, torch.cuda.graph(graph, stream=gc.stream):
        outs = [tensor_model_parallel_all_reduce_add(x, y) for x, y in ins]
    for rep in range(6):
        refs = []
        for j, ((m, n), (x, y)) in enumerate(zip(GRAPH_ADD, ins)):
            nx, ny, ref = make_inputs(tp, rank, 500 + 10 * rep + j, m, n, dtype)
            x.copy_(nx)
            y.copy_(ny)
            refs.append(ref)
        graph.replay()
        torch.cuda.synchronize()
        for o, ref in zip(outs, refs):
            worst = max(worst, bit_mismatch(o, ref))
            calls += 1
        add(900 + rep, *MIXED_ADD[rep % len(MIXED_ADD)])
        rms(*MIXED_RMS[rep % len(MIXED_RMS)])
    graph.reset()
    return {"tp": tp, "calls": calls, "max bitdiff": worst}


def check_mixed_sequence_gfx9(tp, rank, dtype):
    """gfx9: the fused add and the plain lamport all-reduce interleaved on the
    same inboxes and round counters, eager and in one graph, against the
    reference bit for bit; then the fallbacks (past the lamport range, a
    broadcast operand, use_new=False) against x + y then all_reduce, bit for
    bit, as they run exactly that."""
    comm = get_tp_group().device_communicator
    worst, calls = 0, 0

    def add(seed, m, n, nan=False, unaligned=False):
        nonlocal worst, calls
        x, y, ref = make_inputs(tp, rank, seed, m, n, dtype, nan=nan)
        if unaligned:
            x, y = offset_view(x), offset_view(y)
        assert comm.shouldLamportAllReduceAdd(x, y), (m, n)
        worst = max(
            worst, bit_mismatch(tensor_model_parallel_all_reduce_add(x, y), ref)
        )
        calls += 1

    def plain_ar(seed, m, n):
        nonlocal worst, calls
        x, y, ref = make_inputs(tp, rank, seed, m, n, dtype)
        s = x + y
        assert comm.shouldLamportAllReduceAdd(x, y), (m, n)  # lamport size
        worst = max(worst, bit_mismatch(tensor_model_parallel_all_reduce(s), ref))
        calls += 1

    for i, (m, n) in enumerate(MIXED_ADD_GFX9 * 3):
        add(i, m, n, nan=i % 4 == 0)
        if i % 2:
            plain_ar(100 + i, *MIXED_AR_GFX9[i % len(MIXED_AR_GFX9)])

    # the odd ranks' operands one element into their storage: every rank must
    # still take the lamport kernel, the odd ones copying them first
    for i, (m, n) in enumerate(MIXED_ADD_GFX9[:3]):
        add(300 + i, m, n, unaligned=rank % 2 == 1)

    # fallbacks run x + y then all_reduce: the same bits as calling that
    def fallback(x, y, **kw):
        nonlocal calls
        assert not comm.shouldLamportAllReduceAdd(x, y, **kw), (x.shape, y.shape)
        got = tensor_model_parallel_all_reduce_add(x, y, **kw)
        fake = all_reduce_add_fake(x, y)
        assert got.shape == fake.shape and got.dtype == fake.dtype, (
            got.shape,
            fake.shape,
        )
        want = tensor_model_parallel_all_reduce(x + y, **kw)
        assert bit_mismatch(got, want) == 0, ("fallback", x.shape, y.shape, kw)
        calls += 1

    m = LAMPORT_GFX9_MAX_BYTES // (5120 * dtype.itemsize) + 1
    x, y, _ = make_inputs(tp, rank, 77, m, 5120, dtype)
    fallback(x, y)
    fallback(x, y[:1])
    x, y, _ = make_inputs(tp, rank, 78, 8, 5120, dtype)
    fallback(x, y, use_new=False)

    # fp16 with open_fp8_quant leaves the lamport kernel to all_reduce, which may
    # quantize the sum to fp8 on the wire: the bits of calling that, and within
    # the fp8 error of the reference (whatever dtype this run checks)
    for i, m in enumerate(FP8_QUANT_ROWS):
        x, y, ref = make_inputs(tp, rank, 80 + i, m, 2048, torch.float16)
        assert not comm.shouldLamportAllReduceAdd(x, y, ca_fp8_quant=True), m
        got = tensor_model_parallel_all_reduce_add(x, y, open_fp8_quant=True)
        want = tensor_model_parallel_all_reduce(x + y, open_fp8_quant=True)
        assert bit_mismatch(got, want) == 0, ("fp8 quant", m)
        calls += 1
        torch.testing.assert_close(
            got.float(),
            ref.float(),
            rtol=0,
            atol=0.1 * ref.abs().max().item(),
            msg=lambda msg, m=m: f"{rank=} fp8 quant {m}x2048 vs reference\n{msg}",
        )

    # one graph of fused adds and plain all-reduces, replayed with fresh inputs
    ins = [make_inputs(tp, rank, 0, m, n, dtype)[:2] for m, n in GRAPH_ADD_GFX9]
    if rank % 2:  # unaligned operands inside the graph as well
        ins[0] = tuple(offset_view(t) for t in ins[0])
    ar_in = torch.empty(MIXED_AR_GFX9[1], dtype=dtype, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with graph_capture() as gc, torch.cuda.graph(graph, stream=gc.stream):
        outs = []
        for x, y in ins:
            outs.append(tensor_model_parallel_all_reduce_add(x, y))
            ar_out = tensor_model_parallel_all_reduce(ar_in)
    for rep in range(6):
        refs = []
        for j, ((m, n), (x, y)) in enumerate(zip(GRAPH_ADD_GFX9, ins)):
            nx, ny, ref = make_inputs(tp, rank, 500 + 10 * rep + j, m, n, dtype)
            x.copy_(nx)
            y.copy_(ny)
            refs.append(ref)
        ax, ay, ar_ref = make_inputs(tp, rank, 700 + rep, *MIXED_AR_GFX9[1], dtype)
        ar_in.copy_(ax + ay)
        graph.replay()
        torch.cuda.synchronize()
        for o, ref in zip(outs, refs):
            worst = max(worst, bit_mismatch(o, ref))
            calls += 1
        worst = max(worst, bit_mismatch(ar_out, ar_ref))
        calls += 1
        add(900 + rep, *MIXED_ADD_GFX9[rep % len(MIXED_ADD_GFX9)])
    graph.reset()
    return {"tp": tp, "calls": calls, "max bitdiff": worst}


def worker(tp, rank, ms, ns, dtype, init_method):
    torch.cuda.set_device(rank)
    set_custom_all_reduce(True)
    init_distributed_environment(
        world_size=tp, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(tp, 1)
    ca = get_tp_group().device_communicator.ca_comm
    assert ca is not None and not ca.disabled, "custom allreduce is disabled"
    dist.all_reduce(torch.zeros(1, device="cuda"), group=get_tp_group().device_group)
    gfx9 = get_gfx_runtime() in GFX9
    if gfx9:
        assert ca.lamport_enabled, "lamport is off (AITER_CUSTOM_AR_DISABLE_LAMPORT?)"

    rows = [test_case(ca, tp, rank, m, n, dtype) for n in ns for m in ms]
    if gfx9:
        mixed = check_mixed_sequence_gfx9(tp, rank, dtype)
    elif ca._lamport_max_bytes > 0:
        mixed = check_mixed_sequence(ca, tp, rank, dtype)
    else:
        mixed = {}

    torch.cuda.synchronize()
    get_tp_group().barrier()
    destroy_model_parallel()
    destroy_distributed_environment()
    return rows, mixed


def merge_ranks(per_rank):
    """Slowest rank's time and the worst mismatch of any rank, case by case."""
    merged = []
    for cells in zip(*per_rank):
        row = dict(cells[0])
        for k in row:
            if k.endswith((" us", "bitdiff")):
                row[k] = max(c[k] for c in cells)
        merged.append(row)
    return merged


def run_tp(tp, ms, ns, dtype):
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(processes=tp) as pool:
        jobs = [
            pool.apply_async(worker, (tp, r, ms, ns, dtype, init_method))
            for r in range(tp)
        ]
        # a protocol bug hangs instead of failing
        results = [j.get(timeout=3600) for j in jobs]
    rows = merge_ranks([r[0] for r in results])
    mixed = merge_ranks([[r[1]] for r in results])[0] if results[0][1] else None
    return rows, mixed


def main():
    gfx = get_gfx_runtime()
    if gfx not in SUPPORTED_GFX:
        aiter.logger.warning("lamport all-reduce add unsupported on %s; skipping", gfx)
        return
    gfx9 = gfx in GFX9
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description=__doc__,
    )
    add_multigpu_args(
        parser, tp_choices=(2, 4, 8) if gfx9 else (2, 4), dtypes=("bf16", "fp16")
    )
    # gfx9 defaults: the lamport one-shot / two-shot ranges at TP2/4/8 and
    # sizes past them (the fallback), on the hidden sizes of the swept models
    parser.add_argument(
        "-m",
        type=int,
        nargs="*",
        default=(
            [1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 512, 1024]
            if gfx9
            else [1, 8, 48, 96, 288, 409, 819, 1638]
        ),
    )
    parser.add_argument(
        "-n", type=int, nargs="*", default=[4096, 5120, 7168] if gfx9 else [5120]
    )
    args = parser.parse_args()
    ngpus = torch.cuda.device_count()
    tps, dts = resolve_multigpu_args(args)
    # The mixed sequence expects the uncapped lamport ranges.
    for k in ("LAMPORT_ONE_SHOT", "LAMPORT_TWO_SHOT", "LL"):
        os.environ.setdefault(f"AITER_CUSTOM_AR_{k}_MAX_SIZE", str(1 << 30))

    set_start_method("spawn", force=True)
    for dtype in dts:
        rows, mixed = [], []
        for tp in tps:
            if tp > ngpus:
                aiter.logger.warning("tp%d needs %d GPUs, have %d", tp, tp, ngpus)
                continue
            tp_rows, tp_mixed = run_tp(tp, args.m, args.n, dtype)
            rows += tp_rows
            if tp_mixed:
                mixed.append(tp_mixed)
        df = pd.DataFrame(rows)
        aiter.logger.info(
            "all-reduce add %s summary (markdown):\n%s",
            dtype,
            df.to_markdown(index=False, floatfmt=".3g"),
        )
        if mixed:
            aiter.logger.info(
                "all-reduce add %s mixed sequence (markdown):\n%s",
                dtype,
                pd.DataFrame(mixed).to_markdown(index=False),
            )
        if gfx9 and rows:
            # the fused calls keep the bits of all-reducing the sum
            assert df["lamport"].any(), "no case took the fused lamport kernel"
            bad = df[df["lamport"] & (df["prod_route bitdiff"] != 0)]
            assert bad.empty, f"fused all-reduce add mismatches:\n{bad}"
            assert all(r["max bitdiff"] == 0 for r in mixed), mixed


if __name__ == "__main__":
    main()
