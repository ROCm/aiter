# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Correctness and timing of the all-reduce fused with Inkling-2's short
convolution (and, at the MoE site, its residual update): ``OneShotAllReduceSconv``
and ``TwoShotAllReduceSconv`` from ``aiter.ops.flydsl.allreduce_sconv``.

``--scenario verify`` (the default) runs, per world size, schedule, hidden size,
site, input dtype, call-2 dtype (``x_dtype``) and token count, a sequence of
``STEPS`` steps with fresh inputs, so the state each step reads is the one the
previous step wrote, and checks after every step:

1. ``out`` and the state -- the whole conv cache (decode), or the whole window
   tensor and the untouched cache (MTP verify, ``verify_width=8``) -- are
   **bit-exact** against ``short_conv_reference`` applied to the fp32
   rank-order sum, unrounded or rounded once as ``x_dtype`` says (``NaN``
   equal to any ``NaN``). That is the arithmetic of SGLang's Triton kernel
   after production's all-reduce, whose sums are rank-ordered too.
2. Every rank holds the **same** ``out`` and state bits. The state is
   replicated, so a rank-dependent sum would make the ranks diverge silently.

Each case also replays a CUDA graph of the same steps and checks the result
again. The cases include CUDA-graph padding rows / requests (slot 0), rows
without a cache (or unpooled requests), the track copy, ``window_rows``, a
block boundary (no ``partial``), ``-0.0`` sums, NaN and Inf inputs, and inputs
equal to the inbox sentinel.

``--scenario stress`` makes ``STRESS_CALLS`` back-to-back calls per schedule
and mode (attention decode, MoE decode, MoE verify), each with fresh inputs, on
a grid capped at ``STRESS_GRID`` so every workgroup runs several rounds per
call, and with a random device-side delay before each call on random ranks.
The inbox rotates through three buffers per round, and both schedules rely on
no peer getting more than one round ahead of a slow one; skew is what tests
that. Every call's output and the final state are checked bit for bit and
across ranks.

``--scenario bench`` times both fused schedules at the MoE site -- decode
(bf16 in, the fp32 sum to call 2) and verify (both call-2 dtypes) -- against
the all-reduces they replace (``cross_device_reduce`` on bf16, and the upcast
copy + ``cross_device_reduce`` on fp32, the AITER MoE path's EP combine) on a
CUDA graph, slowest rank, with ``flydsl_allreduce_bench``'s method. The
unfused chains (all-reduce + Triton sconv) are measured out of tree.
"""

import argparse
import itertools
import os
import sys
from multiprocessing import Pool, set_start_method

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _path in (_REPO_ROOT, _HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import pandas as pd
import torch
from short_conv_reference import short_conv_decode_ref, short_conv_verify_ref

import aiter

WIDTH = 4
STEPS = 3
# Rows per MTP verify request (DSpark).
VERIFY_WIDTH = 8
SPAWN_TIMEOUT_S = float(os.environ.get("FLYDSL_QR_TIMEOUT", "900"))


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise equal, any NaN equal to any NaN."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    view = torch.int16 if a.element_size() == 2 else torch.int32
    return bool(((a.view(view) == b.view(view)) | (a.isnan() & b.isnan())).all())


def make_case(
    site,
    rows,
    hidden,
    tp,
    *,
    boundary,
    track,
    special,
    seed,
    dtype=torch.bfloat16,
    x_dtype=None,
    verify_width=None,
    window_rows=False,
    n_steps=STEPS,
):
    """Everything one case needs, on the CPU, the same on every rank: per-rank
    inputs for each step, and the shared state and metadata. *dtype* is the
    all-reduce's input (each rank's MoE output, bf16 on the AITER MoE path);
    *x_dtype* what call 2 reads of the sum (``"f32"`` unrounded, ``"bf16"``
    rounded once). *verify_width* makes it an MTP verify case: requests of
    that many rows, metadata per request, a window tensor."""
    g = torch.Generator().manual_seed(seed)
    if x_dtype is None:
        x_dtype = "bf16" if site == "attn" else "f32"
    meta_rows = rows if verify_width is None else rows // verify_width
    slots = 2 * meta_rows + 3
    weight = (torch.randn(hidden, WIDTH, generator=g) * 0.5).to(torch.bfloat16)
    cache = torch.randn(slots, WIDTH - 1, hidden, generator=g).to(torch.bfloat16)
    safe_idx = (torch.randperm(slots - 1, generator=g)[:meta_rows] + 1).to(torch.int64)
    if meta_rows > 2:
        safe_idx[meta_rows // 2] = 0  # a CUDA-graph padding row / request
    cache_mask = torch.rand(meta_rows, generator=g) > 0.2
    if meta_rows == 1:
        cache_mask[0] = True
    trk = window = wrows = None
    if track:
        dests = torch.arange(rows, dtype=torch.int64) + slots
        cache = torch.cat(
            [cache, torch.zeros(rows, WIDTH - 1, hidden, dtype=cache.dtype)]
        )
        trk = (torch.rand(rows, generator=g) > 0.5, dests)
    if verify_width is not None:
        if meta_rows > 2:
            cache_mask[-1] = False  # a request out of the pool
        n_win = meta_rows + 3
        window = torch.randn(n_win, verify_width, WIDTH - 1, hidden, generator=g).to(
            torch.bfloat16
        )
        if window_rows:
            wrows = torch.randperm(n_win, generator=g)[:meta_rows].to(torch.int32)
    steps = []
    for _ in range(n_steps):
        parts = [torch.randn(rows, hidden, generator=g) * 2 for _ in range(tp)]
        if special:
            for p in parts:
                p[0, :4] = -0.0  # a -0.0 sum
            parts[0][0, 4] = float("nan")
            parts[-1][0, 5] = float("inf")
            parts[0][0, 6] = 3e38
            parts[1][0, 6] = 3e38  # overflows to inf in the sum
            if rows > 1:
                for p in parts:
                    p[1, :2] = -0.0  # read back by row 0's successors in verify
        parts = [p.to(dtype) for p in parts]
        if special:
            # The inbox sentinel itself: a bf16 0xFFFF half-word, an fp32 0xFFFFFFFF.
            word = torch.int16 if dtype == torch.bfloat16 else torch.int32
            parts[-1].view(word)[0, 7] = -1
        attention = partial = None
        if site == "moe":
            attention = torch.randn(rows, hidden, generator=g).to(torch.bfloat16)
            if not boundary:
                partial = (torch.randn(rows, hidden, generator=g) * 4).to(
                    torch.bfloat16
                )
                if special:
                    partial[0, :2] = -0.0
                    attention[0, :2] = -0.0
        steps.append((parts, attention, partial))
    return {
        "dtype": dtype,
        "x_dtype": x_dtype,
        "verify_width": verify_width,
        "weight": weight,
        "cache": cache,
        "safe_idx": safe_idx,
        "cache_mask": cache_mask,
        "track": trk,
        "window": window,
        "window_rows": wrows,
        "steps": steps,
    }


def rank_order_sum(parts):
    acc = parts[0].float()
    for p in parts[1:]:
        acc = acc + p.float()
    return acc


def reference_steps(case):
    """``(outs, states)`` after each step, from the rank-order sum: the conv
    cache (decode) or the window tensor (verify)."""
    cache = case["cache"]
    window = case["window"]
    trk = case["track"]
    outs, states = [], []
    for parts, attention, partial in case["steps"]:
        s = rank_order_sum(parts)
        # What the unfused path hands the conv: the fp32 sum itself (the upcast
        # all-reduce's output) or the sum rounded once to bf16.
        x = s if case["x_dtype"] == "f32" else s.to(torch.bfloat16)
        if case["verify_width"] is None:
            out, cache = short_conv_decode_ref(
                x,
                case["weight"],
                cache,
                case["safe_idx"],
                case["cache_mask"],
                track_mask=None if trk is None else trk[0],
                track_indices=None if trk is None else trk[1],
                attention=attention,
                partial=partial,
            )
            states.append(cache)
        else:
            out, window = short_conv_verify_ref(
                x,
                case["weight"],
                case["cache"],
                case["safe_idx"],
                case["cache_mask"],
                window,
                verify_width=case["verify_width"],
                attention=attention,
                partial=partial,
                window_rows=case["window_rows"],
            )
            states.append(window)
        outs.append(out)
    return outs, states


def _init(rank, tp, init_method, stock):
    from aiter.dist.parallel_state import (
        ensure_model_parallel_initialized,
        get_tp_group,
        init_distributed_environment,
        set_custom_all_reduce,
    )

    os.environ["AITER_FLY_AR"] = "0"
    os.environ["AITER_QUICK_REDUCE_QUANTIZATION"] = "NONE"
    torch.cuda.set_device(rank)
    set_custom_all_reduce(stock)
    init_distributed_environment(
        world_size=tp, rank=rank, distributed_init_method=init_method
    )
    ensure_model_parallel_initialized(tp, 1)
    return get_tp_group()


def _teardown(engines, group):
    import torch.distributed as dist

    from aiter.dist.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
    )

    torch.cuda.synchronize()
    dist.barrier(group=group)
    for e in engines:
        e.close()
    destroy_model_parallel()
    destroy_distributed_environment()


def _agree(t: torch.Tensor, group) -> bool:
    """Whether every rank holds the same bits of *t*."""
    import torch.distributed as dist

    flat = t.contiguous().view(torch.uint8).flatten().cpu()
    words = flat[: flat.numel() // 8 * 8].view(torch.int64)
    digest = torch.tensor(
        [int(words.sum()), int((words * torch.arange(words.numel()) % 1000003).sum())],
        dtype=torch.int64,
    )
    got = [torch.empty_like(digest) for _ in range(dist.get_world_size(group))]
    dist.all_gather(got, digest, group=group)
    return all(torch.equal(got[0], x) for x in got)


SCHEDULES = ("oneshot", "twoshot")
# The engine-defining fields of a case.
ENGINE_KEYS = ("schedule", "site", "hidden", "dtype", "x_dtype", "verify_width")


def _engine(schedule, **kw):
    from aiter.ops.flydsl.allreduce_sconv import (
        OneShotAllReduceSconv,
        TwoShotAllReduceSconv,
    )

    cls = OneShotAllReduceSconv if schedule == "oneshot" else TwoShotAllReduceSconv
    eng = cls(**kw)
    eng.preload()
    return eng


def _verify_case(eng, c, rank, tp, dev, group):
    """One case of ``_verify_rank``: ``STEPS`` steps eager, checked after each,
    then all of them replayed from a CUDA graph. Returns the failures."""
    import torch.distributed as dist

    site, hidden, rows = c["site"], c["hidden"], c["rows"]
    case = make_case(
        site,
        rows,
        hidden,
        tp,
        boundary=c["boundary"],
        track=c["track"],
        special=c["special"],
        seed=c["seed"],
        dtype=getattr(torch, c["dtype"]),
        x_dtype=c["x_dtype"],
        verify_width=c["verify_width"],
        window_rows=c["window_rows"],
    )
    ref_outs, ref_states = reference_steps(case)
    verify = case["verify_width"] is not None

    def gpu(t):
        return None if t is None else t.to(dev)

    trk = case["track"]
    shared = {
        "weight": gpu(case["weight"]),
        "safe_idx": gpu(case["safe_idx"]),
        "cache_mask": gpu(case["cache_mask"]),
        "track_mask": None if trk is None else gpu(trk[0]),
        "track_indices": None if trk is None else gpu(trk[1]),
        "window_rows": gpu(case["window_rows"]),
    }
    bufs = [
        (
            gpu(parts[rank]),
            gpu(att),
            gpu(par),
            torch.empty(rows, hidden, dtype=torch.bfloat16, device=dev),
        )
        for parts, att, par in case["steps"]
    ]

    def step(cache, window, inp, att, par, out):
        eng.allreduce_sconv(
            inp,
            shared["weight"],
            cache,
            shared["safe_idx"],
            shared["cache_mask"],
            track_mask=shared["track_mask"],
            track_indices=shared["track_indices"],
            attention=att,
            partial=par,
            out=out,
            window=window,
            window_rows=shared["window_rows"] if verify else None,
        )

    def check(tag, out, ref_out, cache, window, ref_state):
        fails = []
        if not same_bits(out.cpu(), ref_out):
            bad = (out.cpu().float() != ref_out.float()).sum().item()
            fails.append(f"{tag}: out differs ({bad} elems)")
        if verify:
            if not same_bits(window.cpu(), ref_state):
                fails.append(f"{tag}: window differs")
            if not same_bits(cache.cpu(), case["cache"]):
                fails.append(f"{tag}: verify wrote the cache")
        elif not same_bits(cache.cpu(), ref_state):
            fails.append(f"{tag}: cache differs")
        state = window if verify else cache
        if not (_agree(out, group) and _agree(state, group)):
            fails.append(f"{tag}: ranks disagree")
        return fails

    fails = []
    # Eager: one step at a time, checked after each.
    cache, window = gpu(case["cache"]), gpu(case["window"])
    for k, buf in enumerate(bufs):
        step(cache, window, *buf)
        torch.cuda.synchronize()
        fails += check(
            f"eager step {k}", buf[3], ref_outs[k], cache, window, ref_states[k]
        )
    # Graph: every step in one capture, replayed from the initial state.
    cache, window = gpu(case["cache"]), gpu(case["window"])
    for buf in bufs:  # warm-up outside the capture
        step(cache, window, *buf)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for buf in bufs:
            step(cache, window, *buf)
    cache.copy_(gpu(case["cache"]))
    if verify:
        window.copy_(gpu(case["window"]))
    for buf in bufs:
        buf[3].fill_(float("nan"))
    torch.cuda.synchronize()
    dist.barrier(group=group)
    graph.replay()
    torch.cuda.synchronize()
    fails += check(
        "graph replay", bufs[-1][3], ref_outs[-1], cache, window, ref_states[-1]
    )
    del graph
    return fails


def _verify_rank(rank, tp, init_method, cases):
    group = _init(rank, tp, init_method, stock=False).cpu_group
    dev = torch.device(f"cuda:{rank}")
    engines = {}
    for key in sorted(
        {tuple(c[k] for k in ENGINE_KEYS) for c in cases},
        key=lambda k: tuple(str(v) for v in k),
    ):
        kw = dict(zip(ENGINE_KEYS, key))
        engines[key] = _engine(
            kw.pop("schedule"),
            group=group,
            device=dev,
            rank=rank,
            world_size=tp,
            width=WIDTH,
            **{**kw, "dtype": getattr(torch, kw["dtype"])},
        )
    rows_out = []
    try:
        for c in cases:
            eng = engines[tuple(c[k] for k in ENGINE_KEYS)]
            esz = torch.tensor([], dtype=getattr(torch, c["dtype"])).element_size()
            rows_out.append(
                {
                    **{k: c[k] for k in CASE_COLUMNS},
                    "variant": eng.variant(c["rows"] * c["hidden"] * esz),
                    "fails": _verify_case(eng, c, rank, tp, dev, group),
                }
            )
    finally:
        _teardown(engines.values(), group)
    return rows_out


CASE_COLUMNS = (
    "schedule",
    "site",
    "dtype",
    "x_dtype",
    "verify_width",
    "hidden",
    "rows",
    "boundary",
    "track",
    "window_rows",
    "special",
)


def _bench_rank(rank, tp, init_method, hidden, tokens, reps, rounds):
    """Decode at the MoE site (bf16 in, the fp32 sum to call 2), and verify at
    ``VERIFY_WIDTH`` (bf16 in, both call-2 dtypes), against the all-reduces
    they replace; the unfused chains are timed out of tree."""
    import flydsl_allreduce_bench as fab

    tp_group = _init(rank, tp, init_method, stock=True)
    group = tp_group.cpu_group
    ca = tp_group.device_communicator.ca_comm
    dev = torch.device(f"cuda:{rank}")
    modes = {
        "decode": {"x_dtype": "f32", "verify_width": None},
        "verify": {"x_dtype": "f32", "verify_width": VERIFY_WIDTH},
        "verify_bf16": {"x_dtype": "bf16", "verify_width": VERIFY_WIDTH},
    }
    fused = {
        (schedule, mode): _engine(
            schedule,
            group=group,
            device=dev,
            rank=rank,
            world_size=tp,
            hidden=hidden,
            site="moe",
            **kw,
        )
        for schedule in SCHEDULES
        for mode, kw in modes.items()
    }
    tmax = max(tokens)
    case = make_case(
        "moe", tmax, hidden, 1, boundary=False, track=False, special=False, seed=5
    )
    weight = case["weight"].to(dev)
    cache = case["cache"].to(dev)
    safe_idx, cache_mask = case["safe_idx"].to(dev), case["cache_mask"].to(dev)
    attention, partial = case["steps"][0][1].to(dev), case["steps"][0][2].to(dev)
    window = torch.zeros(
        tmax // VERIFY_WIDTH + 1,
        VERIFY_WIDTH,
        WIDTH - 1,
        hidden,
        dtype=torch.bfloat16,
        device=dev,
    )
    x = torch.empty(tmax, hidden, dtype=torch.bfloat16, device=dev)
    x.copy_((torch.randn(tmax, hidden) * 2).to(torch.bfloat16))
    x32 = torch.empty(tmax, hidden, dtype=torch.float32, device=dev)
    out = torch.empty(tmax, hidden, dtype=torch.bfloat16, device=dev)
    ar16 = torch.empty_like(out)
    ar32 = torch.empty_like(x32)
    rows = []
    try:
        for t in tokens:

            def fused_call(schedule, mode, t=t):
                fused[schedule, mode].allreduce_sconv(
                    x[:t],
                    weight,
                    cache,
                    safe_idx,
                    cache_mask,
                    attention=attention[:t],
                    partial=partial[:t],
                    out=out[:t],
                    window=None if mode == "decode" else window,
                )

            def cdr(src, dst):
                reg = (
                    ca.enable_register_for_capturing
                    and torch.cuda.is_current_stream_capturing()
                )
                ca.all_reduce(src, out=dst, use_new=True, registered_input=reg)

            thunks = {
                f"{s} {m}": (lambda s=s, m=m: fused_call(s, m))
                for s in SCHEDULES
                for m in modes
                if m == "decode" or t % VERIFY_WIDTH == 0
            }
            thunks["cdr bf16"] = lambda t=t: cdr(x[:t], ar16[:t])
            thunks["upcast + cdr fp32"] = lambda t=t: (
                x32[:t].copy_(x[:t]),
                cdr(x32[:t], ar32[:t]),
            )
            graphs = {n: fab.capture(th) for n, th in thunks.items()}
            times = fab.time_graphs(graphs, group, reps=reps, rounds=rounds)
            rows.append({"T": t, "bytes": t * hidden * 2, "us": times})
            del graphs
    finally:
        _teardown(fused.values(), group)
    return rows


def _spawn(target, tp, **kw):
    from aiter.dist.utils import get_distributed_init_method, get_ip, get_open_port

    init = get_distributed_init_method(get_ip(), get_open_port())
    pool = Pool(tp)
    try:
        futs = [pool.apply_async(target, (r, tp, init), kw) for r in range(tp)]
        res = [f.get(timeout=SPAWN_TIMEOUT_S) for f in futs]
    except Exception:
        pool.terminate()
        raise
    else:
        pool.close()
    finally:
        pool.join()
    return res


# (site, dtype, x_dtype, boundary) of the decode cases: the attention site; the
# MoE site as the AITER MoE path runs it (bf16 in, the fp32 sum to call 2),
# with and without partial; the combined contract (the sum rounded once); and
# fp32 inputs.
DECODE_SITES = (
    ("attn", "bfloat16", "bf16", False),
    ("moe", "bfloat16", "f32", False),
    ("moe", "bfloat16", "f32", True),
    ("moe", "bfloat16", "bf16", False),
    ("moe", "float32", "f32", False),
)
# (dtype, x_dtype, boundary) of the verify cases (MoE site).
VERIFY_SITES = (
    ("bfloat16", "f32", False),
    ("bfloat16", "f32", True),
    ("bfloat16", "bf16", False),
    ("float32", "f32", False),
)


def verify_cases(schedules, hiddens, tokens, requests):
    cases = []
    for schedule, hidden in itertools.product(schedules, hiddens):
        for rows, (site, dtype, x_dtype, boundary), track, special in itertools.product(
            tokens, DECODE_SITES, (False, True), (False, True)
        ):
            cases.append(
                {
                    "schedule": schedule,
                    "site": site,
                    "dtype": dtype,
                    "x_dtype": x_dtype,
                    "verify_width": None,
                    "hidden": hidden,
                    "rows": rows,
                    "boundary": boundary,
                    "track": track,
                    "window_rows": False,
                    "special": special,
                }
            )
        for batch, (dtype, x_dtype, boundary), wrows, special in itertools.product(
            requests, VERIFY_SITES, (False, True), (False, True)
        ):
            cases.append(
                {
                    "schedule": schedule,
                    "site": "moe",
                    "dtype": dtype,
                    "x_dtype": x_dtype,
                    "verify_width": VERIFY_WIDTH,
                    "hidden": hidden,
                    "rows": batch * VERIFY_WIDTH,
                    "boundary": boundary,
                    "track": False,
                    "window_rows": wrows,
                    "special": special,
                }
            )
    for seed, c in enumerate(cases, start=1):
        c["seed"] = seed
    return cases


STRESS_CALLS = 200
STRESS_GRID = 4


def _stress_rank(rank, tp, init_method, schedule, site, verify_width, hidden, rows):
    """One rank of a stress run (see the module docstring). Returns failures."""
    import numpy as np
    import torch.distributed as dist

    from aiter.ops.flydsl.allreduce_policy import OneShotRung

    group = _init(rank, tp, init_method, stock=False).cpu_group
    dev = torch.device(f"cuda:{rank}")
    ladder = (
        (
            OneShotRung(
                min_bytes=0, atoms=1, grid_cap=STRESS_GRID, fanout="peer", block=64
            ),
        )
        if schedule == "oneshot"
        else ((0, 1, STRESS_GRID, 1),)
    )
    eng = _engine(
        schedule,
        group=group,
        device=dev,
        rank=rank,
        world_size=tp,
        hidden=hidden,
        site=site,
        width=WIDTH,
        verify_width=verify_width,
        ladder=ladder,
    )
    verify = verify_width is not None
    if verify:
        rows -= rows % verify_width
    case = make_case(
        site,
        rows,
        hidden,
        tp,
        boundary=False,
        track=not verify,
        special=False,
        seed=17,
        verify_width=verify_width,
        window_rows=verify,
        n_steps=STRESS_CALLS,
    )
    ref_outs, ref_states = reference_steps(case)
    trk = case["track"]
    weight, safe_idx, cache_mask = (
        case[k].to(dev) for k in ("weight", "safe_idx", "cache_mask")
    )
    kw = (
        {"window_rows": case["window_rows"].to(dev)}
        if verify
        else {"track_mask": trk[0].to(dev), "track_indices": trk[1].to(dev)}
    )
    inputs = [
        (
            parts[rank].to(dev),
            None if att is None else att.to(dev),
            None if par is None else par.to(dev),
        )
        for parts, att, par in case["steps"]
    ]
    outs = torch.empty(STRESS_CALLS, rows, hidden, dtype=torch.bfloat16, device=dev)
    cache = case["cache"].to(dev)
    window = None if not verify else case["window"].to(dev)
    rng = np.random.default_rng(1000 + rank)
    torch.cuda.synchronize()
    dist.barrier(group=group)
    for k, (inp, att, par) in enumerate(inputs):
        if rng.random() < 0.5:
            torch.cuda._sleep(int(rng.integers(1, 200_000)))
        eng.allreduce_sconv(
            inp,
            weight,
            cache,
            safe_idx,
            cache_mask,
            attention=att,
            partial=par,
            out=outs[k],
            window=window,
            **kw,
        )
    torch.cuda.synchronize()
    fails = []
    bad = [k for k in range(STRESS_CALLS) if not same_bits(outs[k].cpu(), ref_outs[k])]
    if bad:
        fails.append(f"{len(bad)} calls differ, first {bad[0]}")
    state = window if verify else cache
    if not same_bits(state.cpu(), ref_states[-1]):
        fails.append("final state differs")
    if not (_agree(outs, group) and _agree(state, group)):
        fails.append("ranks disagree")
    _teardown([eng], group)
    return fails


def stress_allreduce_sconv(tp, schedules, hidden, rows):
    df = []
    for schedule, (site, verify_width) in itertools.product(
        schedules, (("attn", None), ("moe", None), ("moe", VERIFY_WIDTH))
    ):
        per_rank = _spawn(
            _stress_rank,
            tp,
            schedule=schedule,
            site=site,
            verify_width=verify_width,
            hidden=hidden,
            rows=rows,
        )
        fails = sorted({f for pr in per_rank for f in pr})
        df.append(
            {
                "tp": tp,
                "schedule": schedule,
                "site": site,
                "verify_width": verify_width,
                "hidden": hidden,
                "rows": rows,
                "calls": STRESS_CALLS,
                "result": "ok" if not fails else "; ".join(fails),
            }
        )
    return pd.DataFrame(df)


def test_allreduce_sconv(tp, schedules, hiddens, tokens, requests):
    per_rank = _spawn(
        _verify_rank, tp, cases=verify_cases(schedules, hiddens, tokens, requests)
    )
    df = []
    for i, row in enumerate(per_rank[0]):
        fails = sorted({f for pr in per_rank for f in pr[i]["fails"]})
        df.append(
            {
                "tp": tp,
                **{k: v for k, v in row.items() if k != "fails"},
                "result": "ok" if not fails else "; ".join(fails),
            }
        )
    return pd.DataFrame(df)


def bench_allreduce_sconv(tp, hidden, tokens, reps=20, rounds=5):
    per_rank = _spawn(
        _bench_rank, tp, hidden=hidden, tokens=tokens, reps=reps, rounds=rounds
    )
    df = []
    for i, row in enumerate(per_rank[0]):
        us = {f"{n} us": max(pr[i]["us"][n] for pr in per_rank) for n in row["us"]}
        df.append(
            {"tp": tp, "hidden": hidden, "T": row["T"], "bytes": row["bytes"], **us}
        )
    return pd.DataFrame(df)


def main():
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() not in ("gfx942", "gfx950"):
        aiter.logger.warning(
            "one-shot sconv unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--scenario", choices=("verify", "stress", "bench"), default="verify"
    )
    parser.add_argument(
        "--tp",
        type=int,
        nargs="*",
        default=None,
        help="world sizes (default: 2, 4, 8 that fit the GPUs)",
    )
    parser.add_argument(
        "--schedule", nargs="*", choices=SCHEDULES, default=list(SCHEDULES)
    )
    parser.add_argument("--hidden", type=int, nargs="*", default=[2304, 4608])
    parser.add_argument("-m", "--tokens", type=int, nargs="*", default=None)
    parser.add_argument(
        "--requests",
        type=int,
        nargs="*",
        default=[1, 3, 9],
        help=f"verify requests of {VERIFY_WIDTH} rows (verify scenario)",
    )
    args = parser.parse_args()
    set_start_method("spawn", force=True)
    tps = args.tp or [w for w in (2, 4, 8) if w <= torch.cuda.device_count()]
    failed = False
    for tp in tps:
        if args.scenario == "verify":
            df = test_allreduce_sconv(
                tp,
                args.schedule,
                args.hidden,
                args.tokens or [1, 3, 8, 17],
                args.requests,
            )
            failed |= bool((df["result"] != "ok").any())
            aiter.logger.info(
                "allreduce_sconv verify TP%d:\n%s", tp, df.to_markdown(index=False)
            )
        elif args.scenario == "stress":
            for hidden in args.hidden:
                for rows in args.tokens or [24]:
                    df = stress_allreduce_sconv(tp, args.schedule, hidden, rows)
                    failed |= bool((df["result"] != "ok").any())
                    aiter.logger.info(
                        "allreduce_sconv stress TP%d:\n%s",
                        tp,
                        df.to_markdown(index=False),
                    )
        else:
            for hidden in args.hidden:
                df = bench_allreduce_sconv(
                    tp, hidden, args.tokens or [1, 8, 16, 32, 40, 64, 128, 256, 512]
                )
                aiter.logger.info(
                    "allreduce_sconv bench TP%d H=%d:\n%s",
                    tp,
                    hidden,
                    df.to_markdown(index=False, floatfmt=".2f"),
                )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
