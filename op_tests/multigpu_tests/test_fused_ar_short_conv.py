# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Multi-GPU test of fused_allreduce_short_conv: the custom all-reduce of bf16
rows in fp32 with a short convolution's decode step in its stage 2, against the
all-reduce into fp32 (``custom_all_reduce(x, out_dtype=torch.float32)``) followed
by the convolution in torch.

Every rank draws every rank's rows from one seed. The reference all-reduce must
equal their fp32 sum in rank order bit for bit ("ar err"). The reference
convolution runs each fma correctly rounded to fp32 (fmaF32), then the adds and
the scale in fp32, in the kernel's order. Checks per case, on every rank, each
the fraction not equal bit for bit, which must be 0:

  out err    out
  state err  conv_state, every slot

On the registered capture path, each graph case is captured again with odd
ranks' inp 2B past an 8B boundary, which _capture_upcast_input copies
("shifted out err", "shifted state err"). Each capture must record one graph
buffer on the registered path and none on the copy-in path ("buffers err").

Cases: rows 1, 33, 40, 48 and 64 of 4608 and 33 of 2048; every mix of bf16 and
fp32 for weight, conv_state and attention / partial / out; with and without
partial and track copies. Rows map to distinct slots, some to the padding slot 0
and some without state, and the track slots are others. Each case runs eagerly
through the copy-in pool; the all-bf16 and all-fp32 mixes also run as CUDA
graphs on the registered and copy-in capture paths, replayed on two input
sets with the state reset and out NaN-filled before each replay. One case
makes out a convolution of fp32 denormals, which the kernel must keep, as a
separate kernel built without denormal flushing does. Two cases (all-bf16 and
all-fp32) put rows and track copies on slots outside conv_state's 1..slots-1,
which the kernel must neither read nor write ("bounds err": guard slots around
conv_state). The argument checks must raise before any launch ("throws err").

    python3 test_fused_ar_short_conv.py           # the largest TP that fits
    python3 test_fused_ar_short_conv.py --full    # TP 2, 4 and 8

On an arch outside FUSED_AR_SHORT_CONV_GFX (gfx942, gfx950) it skips.
"""

import argparse
import itertools
import time
from multiprocessing import Pool, freeze_support, set_start_method

import pandas as pd
import torch

from aiter import dtypes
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
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.custom_all_reduce import (
    FUSED_AR_SHORT_CONV_GFX,
    fused_allreduce_short_conv,
    get_graph_buffer_count,
    launch_fused_allreduce_short_conv,
)
from aiter.test_common import add_multigpu_args, resolve_multigpu_args

set_start_method("spawn", force=True)

SHAPES = [(1, 4608), (33, 4608), (40, 4608), (48, 4608), (64, 4608), (33, 2048)]
MIXES = list(itertools.product((dtypes.bf16, dtypes.fp32), repeat=3))
GRAPH_MIXES = [(dtypes.bf16,) * 3, (dtypes.fp32,) * 3]
CAPTURE_PATHS = ["registered", "copy_in"]
SCALE = 5**-0.5
WIDTH = 4
TIMEOUT_S = 1800


def makeCase(tp, rank, seed, rows, dim, mix, partial, track):
    """This rank's operands and every rank's rows, from one seed on every rank."""
    w_dtype, s_dtype, io_dtype = mix
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def randn(*shape, dtype):
        return torch.randn(shape, dtype=torch.float32, device="cuda", generator=gen).to(
            dtype
        )

    xs = [randn(rows, dim, dtype=dtypes.bf16) for _ in range(tp)]
    slots = 2 * rows + 2
    perm = torch.randperm(slots - 1, device="cuda", generator=gen) + 1
    indices = perm[:rows].clone()
    has_state = torch.ones(rows, dtype=torch.bool, device="cuda")
    has_state[1::7] = False
    if rows > 2:
        indices[-2:] = 0  # the padding slot
    ops = {
        "inp": xs[rank],
        "attention": randn(rows, dim, dtype=io_dtype),
        "weight": randn(dim, WIDTH, dtype=w_dtype),
        "conv_state": randn(slots, WIDTH - 1, dim, dtype=s_dtype),
        "conv_state_indices": indices,
        "has_state": has_state,
        "partial": randn(rows, dim, dtype=io_dtype) if partial else None,
        "track_mask": None,
        "track_indices": None,
    }
    if track:
        mask = torch.zeros(rows, dtype=torch.bool, device="cuda")
        mask[::3] = True
        ops["track_mask"] = mask
        ops["track_indices"] = perm[rows : 2 * rows].clone()
    return ops, xs


def sumFp32(xs):
    acc = xs[0].float()
    for x in xs[1:]:
        acc += x.float()
    return acc


def fmaF32(a, b, c):
    """fma(a, b, c) of fp32 tensors, rounded once to fp32. a * b is exact in
    float64. The sum with c is rounded to odd in float64: TwoSum gives its
    rounding error, and an inexact result with an even last bit moves one ulp
    towards the exact sum. Rounding that to fp32 gives the exact sum's rounding,
    as float64 keeps more than fp32's 24 bits plus 2."""
    p = a.double() * b.double()
    c = c.double()
    s = p + c
    t = s - p
    err = (p - (s - t)) + (c - t)
    inexact_even = (err != 0) & ((s.view(torch.int64) & 1) == 0)
    away = torch.copysign(torch.full_like(s, float("inf")), err)
    return torch.where(inexact_even, torch.nextafter(s, away), s).float()


def reference(ops, sums):
    """out and the updated conv_state, from the fp32 sums, in the kernel's order.
    A row on a slot outside 1..slots-1 reads zeros and writes no state, and no
    track copy goes to such a slot."""
    rows = sums.shape[0]
    state = ops["conv_state"].clone()
    slots = state.shape[0]
    idx = ops["conv_state_indices"]
    has = ops["has_state"] & (idx > 0) & (idx < slots)
    window_old = ops["conv_state"][torch.where(has, idx, 0)]
    old = torch.where(has[:, None, None], window_old.float(), 0.0)  # [rows, 3, dim]
    w = ops["weight"].float()
    conv = torch.zeros_like(sums)
    for tap in range(WIDTH - 1):
        conv = fmaF32(old[:, tap], w[:, tap], conv)
    conv = fmaF32(sums, w[:, WIDTH - 1], conv)
    conv = conv + sums
    conv = conv * torch.tensor(SCALE, dtype=torch.float32)
    att = ops["attention"].float()
    if ops["partial"] is None:
        total = att + conv
    else:
        total = torch.zeros_like(conv) + ops["partial"].float()
        total = total + att
        total = total + conv
    out = total.to(ops["attention"].dtype)
    window = torch.cat([window_old[:, 1:], sums[:, None].to(state.dtype)], dim=1)
    rows_w = torch.arange(rows, device=sums.device)[has]
    state[idx[has]] = window[rows_w]
    if ops["track_mask"] is not None:
        tidx = ops["track_indices"]
        t = has & ops["track_mask"] & (tidx > 0) & (tidx < slots)
        state[tidx[t]] = window[torch.arange(rows, device=sums.device)[t]]
    return out, state


def bitError(x, ref):
    """The fraction of x not equal to ref bit for bit."""
    bits = torch.int32 if ref.dtype == dtypes.fp32 else torch.int16
    return (x.view(bits) != ref.view(bits)).sum().item() / max(ref.numel(), 1)


def runFused(ca, ops, registered):
    pool = ca._pool["input"]
    reg_ptr, reg_bytes = (0, 0) if registered else (pool.data_ptr, pool.max_size)
    return launch_fused_allreduce_short_conv(
        ca._ptr,
        ops["inp"],
        ops["attention"],
        ops["weight"],
        ops["conv_state"],
        ops["conv_state_indices"],
        ops["has_state"],
        SCALE,
        partial=ops["partial"],
        track_mask=ops["track_mask"],
        track_indices=ops["track_indices"],
        reg_ptr=reg_ptr,
        reg_bytes=reg_bytes,
    )


def checkEager(ca, tp, rank, seed, rows, dim, mix, partial, track):
    ops, xs = makeCase(tp, rank, seed, rows, dim, mix, partial, track)
    sums = ca.custom_all_reduce(ops["inp"], out_dtype=torch.float32)
    ar_err = 1.0 if sums is None else bitError(sums, sumFp32(xs))
    ref_out, ref_state = reference(ops, sumFp32(xs))
    out = runFused(ca, ops, registered=False)
    torch.cuda.synchronize()
    return {
        "ar err": ar_err,
        "out err": bitError(out, ref_out),
        "state err": bitError(ops["conv_state"], ref_state),
    }


def checkGraph(ca, tp, rank, seed, rows, dim, mix, partial, track, path, graphs):
    """The case captured on path and replayed (replayCase). On the registered
    path it is captured again with odd ranks' inp 2B past an 8B boundary,
    which the kernel then loads from the copy _capture_upcast_input makes."""
    args = (ca, tp, rank, seed, rows, dim, mix, partial, track, path, graphs)
    errs = replayCase(*args, shifted=False)
    if path == "registered":
        shifted = replayCase(*args, shifted=rank % 2 == 1)
        errs["shifted out err"] = shifted["out err"]
        errs["shifted state err"] = shifted["state err"]
        errs["buffers err"] = max(errs["buffers err"], shifted["buffers err"])
    return errs


def replayCase(
    ca, tp, rank, seed, rows, dim, mix, partial, track, path, graphs, shifted
):
    """Capture once, then replay on two input sets written in place. The
    capture must record one graph buffer where the ranks agreed on the
    registered path and none on copy-in ("buffers err"), so every rank
    records as many."""
    ops, _ = makeCase(tp, rank, seed, rows, dim, mix, partial, track)
    if shifted:
        buf = torch.empty(ops["inp"].numel() + 1, dtype=dtypes.bf16, device="cuda")
        ops["inp"] = buf[1:].view(ops["inp"].shape).copy_(ops["inp"])
    state0 = ops["conv_state"].clone()
    ca.enable_register_for_capturing = path == "registered"
    graph = torch.cuda.CUDAGraph()
    with graph_capture() as gc, torch.cuda.graph(graph, stream=gc.stream):
        inp, registered = ca._capture_upcast_input(ops["inp"])
        out = runFused(ca, {**ops, "inp": inp}, registered=registered)
        recorded = get_graph_buffer_count(ca._ptr)
    graphs.append((graph, ops, out))
    errs = {
        "out err": 0.0,
        "state err": 0.0,
        "buffers err": float(recorded != int(registered)),
    }
    for k in range(2):
        new, xs = makeCase(tp, rank, seed + 1000 * k, rows, dim, mix, partial, track)
        for name in ("inp", "attention", "weight", "partial"):
            if ops[name] is not None:
                ops[name].copy_(new[name])
        ops["conv_state"].copy_(state0)
        out.fill_(float("nan"))
        ref_out, ref_state = reference(ops, sumFp32(xs))
        graph.replay()
        torch.cuda.synchronize()
        errs["out err"] = max(errs["out err"], bitError(out, ref_out))
        errs["state err"] = max(
            errs["state err"], bitError(ops["conv_state"], ref_state)
        )
    return errs


def checkDenormals(ca, tp, rank):
    """fp32 denormals in the convolution: zero inputs and attention, and fp32
    weights of order 2^-140, so that out is the convolution of the state alone,
    made of denormal products. A kernel that flushes them writes zeros. The
    reference runs on the CPU, which keeps denormals; "denormal err" is 1 if
    fewer than half of its out values are denormal, which would leave the case
    unable to fail."""
    mix = (dtypes.fp32,) * 3
    ops, _ = makeCase(tp, rank, 11, 33, 4608, mix, False, False)
    ops["inp"].zero_()
    ops["attention"].zero_()
    ops["weight"] = (ops["weight"].cpu() * 2.0**-140).cuda()
    cpu = {k: None if v is None else v.cpu() for k, v in ops.items()}
    ref_out, ref_state = reference(cpu, torch.zeros(ops["inp"].shape))
    out = runFused(ca, ops, registered=False)
    torch.cuda.synchronize()
    tiny = torch.finfo(torch.float32).tiny
    denormal = ((ref_out != 0) & (ref_out.abs() < tiny)).float().mean().item()
    return {
        "out err": bitError(out.cpu(), ref_out),
        "state err": bitError(ops["conv_state"].cpu(), ref_state),
        "denormal err": float(denormal < 0.5),
    }


def checkBounds(ca, tp, rank, mix):
    """Rows and track copies on slots outside 1..slots-1: slot 0 (the padding
    slot), -1, slots, slots + 1, and the extreme int64 values. conv_state is a
    view of a buffer with one guard slot before it and two after it, which the
    kernel must leave as they were ("bounds err"); out and the state must match
    the reference, which reads zeros for such rows and writes none of those
    slots."""
    ops, xs = makeCase(tp, rank, 13, 33, 4608, mix, False, True)
    state = ops["conv_state"]
    slots = state.shape[0]
    backing = torch.randn((slots + 3, *state.shape[1:]), device="cuda")
    backing = backing.to(state.dtype)
    backing[1 : slots + 1] = state
    ops["conv_state"] = backing[1 : slots + 1]
    guards = backing.clone()
    # rows 1, 8, 15, ... have no state; rows 0, 3, 6, ... have track copies
    idx, track = ops["conv_state_indices"], ops["track_indices"]
    idx[0], idx[2], idx[4] = slots, slots + 1, -1
    track[6], track[9], track[12], track[18] = 0, -1, slots, slots + 1
    # extreme int64 indices (rows 5, 7 have state; rows 21, 24 have track copies
    # and state): the kernel must not form slot * stride from them
    big, small = torch.iinfo(torch.int64).max, torch.iinfo(torch.int64).min
    idx[5], idx[7] = big, small
    track[21], track[24] = big, small
    ref_out, ref_state = reference(ops, sumFp32(xs))
    out = runFused(ca, ops, registered=False)
    torch.cuda.synchronize()
    outside = torch.cat([backing[:1], backing[slots + 1 :]])
    kept = torch.cat([guards[:1], guards[slots + 1 :]])
    return {
        "out err": bitError(out, ref_out),
        "state err": bitError(ops["conv_state"], ref_state),
        "bounds err": bitError(outside, kept),
    }


def checkThrows(ca, tp, rank):
    """Each call must raise RuntimeError with its own message before any launch."""
    ops, _ = makeCase(tp, rank, 7, 8, 4608, (dtypes.bf16,) * 3, True, True)

    def call(**changes):
        return lambda: runFused(ca, {**ops, **changes}, registered=False)

    def registeredCall(**changes):
        return lambda: runFused(ca, {**ops, **changes}, registered=True)

    def rawRegisteredCall(out):
        # the op itself, whose out the caller passes; inp is registered
        return lambda: fused_allreduce_short_conv(
            ca._ptr,
            ops["inp"],
            out,
            ops["attention"],
            ops["weight"],
            ops["conv_state"],
            ops["conv_state_indices"],
            ops["has_state"].view(torch.uint8),
            SCALE,
        )

    rows, dim = ops["inp"].shape
    shifted = torch.empty(rows * dim + 1, dtype=dtypes.bf16, device="cuda")[1:]
    in_state = ops["conv_state"].view(-1)[: rows * dim].view(rows, dim)
    overlap = "out and conv_state must not overlap a registered inp"
    calls = [
        (call(inp=ops["inp"].half()), "inp must be a contiguous bf16"),
        (call(inp=ops["inp"][:, :-2]), "inp must be a contiguous bf16"),
        (call(inp=ops["inp"][:, :-1].contiguous()), "dim must be a multiple of 4"),
        (call(attention=shifted.view(rows, dim)), "attention must be a contiguous"),
        (call(partial=ops["partial"].float()), "partial must be a contiguous"),
        (call(weight=ops["weight"][:, :3].contiguous()), "weight must be"),
        (call(conv_state=ops["conv_state"][:, :2]), "conv_state must be"),
        (
            call(conv_state_indices=ops["conv_state_indices"].int()),
            "conv_state_indices",
        ),
        (call(has_state=ops["has_state"][:-1]), "has_state must be"),
        (call(has_state=ops["has_state"].long()), "has_state must be"),
        (call(track_mask=ops["track_mask"].long()), "track_mask must be"),
        (call(track_indices=None), "come together"),
        (
            registeredCall(inp=shifted.view(rows, dim)),
            "a registered inp must be 8B aligned",
        ),
        (registeredCall(inp=in_state), overlap),
        (rawRegisteredCall(ops["inp"]), overlap),
        (call(inp=ops["inp"].cpu()), "inp must be on a GPU"),
    ]
    errs = []
    for fn, fragment in calls:
        try:
            fn()
        except RuntimeError as e:
            errs.append(fragment not in str(e))
        else:
            errs.append(True)
    return float(max(errs))


def _worker(tp, rank, init_method):
    torch.cuda.set_device(rank)
    set_custom_all_reduce(True)
    graphs = []
    try:
        init_distributed_environment(
            world_size=tp, rank=rank, distributed_init_method=init_method
        )
        ensure_model_parallel_initialized(tp, 1)
        ca = get_tp_group().device_communicator.ca_comm
        rows_out = [
            {"case": "throws", "throws err": checkThrows(ca, tp, rank)},
            {"case": "denormals", **checkDenormals(ca, tp, rank)},
        ]
        for mix in GRAPH_MIXES:
            mix_name = "/".join(str(d).removeprefix("torch.") for d in mix)
            rows_out.append(
                {"case": f"bounds {mix_name}", **checkBounds(ca, tp, rank, mix)}
            )
        cases = itertools.product(SHAPES, MIXES, (False, True), (False, True))
        for seed, ((rows, dim), mix, partial, track) in enumerate(cases, start=1):
            name = (
                f"{rows}x{dim} w/state/io "
                + "/".join(str(d).removeprefix("torch.") for d in mix)
                + f" partial={partial} track={track}"
            )
            args = (ca, tp, rank, seed, rows, dim, mix, partial, track)
            rows_out.append({"case": f"eager {name}", **checkEager(*args)})
            if mix in GRAPH_MIXES:
                for path in CAPTURE_PATHS:
                    errs = checkGraph(*args, path, graphs)
                    rows_out.append({"case": f"graph {path} {name}", **errs})
        torch.cuda.synchronize()
        get_tp_group().barrier()
        return rows_out
    finally:
        # after an exception too, as test_custom_allreduce.py's workers do
        graphs.clear()
        destroy_model_parallel()
        destroy_distributed_environment()


def waitAll(jobs, timeout):
    """Every job's result. The first job that fails raises at once: its peers
    may wait for it inside a collective until the Pool terminates them."""
    deadline = time.monotonic() + timeout
    while not all(j.ready() for j in jobs):
        for j in jobs:
            if j.ready() and not j.successful():
                j.get()
        if time.monotonic() > deadline:
            raise TimeoutError(f"the ranks did not finish within {timeout} s")
        time.sleep(1)
    return [j.get() for j in jobs]


def run_tp(tp):
    """One process group of tp ranks; per case the worst rank's errors."""
    init_method = get_distributed_init_method(get_ip(), get_open_port())
    with Pool(processes=tp) as pool:
        jobs = [
            pool.apply_async(_worker, (tp, rank, init_method)) for rank in range(tp)
        ]
        per_rank = waitAll(jobs, TIMEOUT_S)
    rows = []
    for case in zip(*per_rank):
        row = {"tp": tp, "case": case[0]["case"]}
        for k in case[0]:
            if k.endswith(" err"):
                row[k] = max(r[k] for r in case)
        rows.append(row)
    return rows


def failures(row):
    return {
        col: err
        for col, err in row.items()
        if col.endswith(" err") and not pd.isna(err) and err > 0
    }


parser = argparse.ArgumentParser(
    formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__
)
add_multigpu_args(parser, tp_choices=(2, 4, 8), dtypes=None)

if __name__ == "__main__":
    freeze_support()
    args = parser.parse_args()
    gfx = get_gfx_runtime()
    if gfx not in FUSED_AR_SHORT_CONV_GFX:
        print(
            "fused_allreduce_short_conv runs on "
            f"{', '.join(FUSED_AR_SHORT_CONV_GFX)}, not {gfx}; skipping"
        )
        raise SystemExit(0)
    tps, _ = resolve_multigpu_args(args)
    if not tps:
        print("fused_allreduce_short_conv needs at least 2 GPUs; skipping")
        raise SystemExit(0)
    rows = []
    for tp in tps:
        rows += run_tp(tp)
    df = pd.DataFrame(rows)
    print(df.to_markdown(index=False))
    failed = [f"tp{r['tp']} {r['case']}: {failures(r)}" for r in rows if failures(r)]
    print(f"{len(rows) - len(failed)} of {len(rows)} cases pass")
    lines = [f"{len(failed)} fused_allreduce_short_conv case(s) failed:", *failed]
    assert not failed, "\n".join(lines)
