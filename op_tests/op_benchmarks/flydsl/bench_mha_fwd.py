# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Perf-only benchmark for the FlyDSL m32x8 MHA forward kernel on gfx1250.

This is the performance companion to ``op_tests/flydsl_tests/test_flydsl_mha_fwd.py`` — it drives
the same public interface (``flash_attn_func`` / ``flash_attn_varlen_func`` in
``aiter/ops/mha.py``) but computes NO reference and checks NO correctness. It only
times the kernel and reports latency / TFLOPS / TB-s.

The m32x8 kernel (``fmha_fwd_prefill_a16w16_m32x8.py``, dispatched as ``*_m32x8``) serves
D_qk in {64, 128, 192, 256} against D_v in {64, 128} -- the routers gate the two
independently, so all eight combinations dispatch here.

``AITER_ENABLE_EXPERIMENTAL=1`` is NOT a blanket gate on m32x8: it only makes the
gfx1250 ASM path decline the shapes it would otherwise claim (D_qk 64/128/192), yielding
them here. Shapes the ASM path never claims route to m32x8 either way. This harness
still asserts the env var and spies on the dispatch entry, so a silent fallthrough to
another backend fails loudly rather than quietly timing the wrong kernel.

Two modes:

1. Detailed args — drive one exact shape from the CLI:
     AITER_ENABLE_EXPERIMENTAL=1 python op_tests/op_benchmarks/flydsl/bench_mha_fwd.py \\
         --layout thd -b 2 -sq 4095 -sk 4095 -nh 16 -nhkv 4 -c

2. Predefined cases — replay curated shapes by id:
     AITER_ENABLE_EXPERIMENTAL=1 python op_tests/op_benchmarks/flydsl/bench_mha_fwd.py --case 0 4
     AITER_ENABLE_EXPERIMENTAL=1 python op_tests/op_benchmarks/flydsl/bench_mha_fwd.py --list   # show, don't run

seqlen ranges 0..2^17; the cases sprinkle in odd (non-power-of-two) lengths. Each case
shape is replayed at the four hdim pairs in ``_HDIM_PAIRS`` (128/128, 192/128, 256/128,
64/64); the other routed pairs are reachable from detailed args, not the case table.
Defaults: --warmup 2 --repeat 5.
"""

import argparse
import contextlib
import math
import os
import sys

# AITER_ENABLE_EXPERIMENTAL makes the gfx1250 ASM path decline the shapes it would
# otherwise claim, yielding them to m32x8; this harness targets exactly that kernel,
# so enable it automatically. Must be set
# BEFORE aiter is imported so both the Python gate (is_experimental_enabled reads
# os.environ live) and the C++ side see it. Force it on rather than setdefault:
# the test cannot run the kernel under test without it.
os.environ["AITER_ENABLE_EXPERIMENTAL"] = "1"

import pandas as pd
import torch

# NOTE: aiter is imported lazily inside main()/run_perf so `--list` (and --help)
# stay cheap — importing aiter triggers the heavy JIT module build/load.

DEFAULT_HDIM_QK = 128
DEFAULT_HDIM_V = 128


# ============================================================================
# Timing + dispatch verification
# ============================================================================


def _time_fn(fn, warmup, repeat):
    """Average latency (ms) over ``repeat`` runs after ``warmup`` un-timed runs."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    latencies = []
    for _ in range(repeat):
        start_event.record()
        fn()
        end_event.record()
        end_event.synchronize()
        latencies.append(start_event.elapsed_time(end_event))
    return sum(latencies) / len(latencies)


@contextlib.contextmanager
def _verify_dispatch(layout):
    """Spy on the m32x8 kernel entry so a silent fall-through to CK is a hard error.

    The public wrappers only route the 128/128 bf16 path to the FlyDSL m32x8 kernel
    when ``AITER_ENABLE_EXPERIMENTAL=1`` and the shape is supported; otherwise they
    return None and the caller runs CK, which would quietly report perf for the wrong
    kernel. Patch the innermost entry with a counting wrapper and assert it fired.
    """
    import aiter.ops.flydsl.fmha_kernels as fk

    # fmha_kernels imports the entries under aliases, and there are two families now
    # (a16w16 and the 8-bit a8w8 sibling), so watch whichever one this dtype routes to.
    if layout == "paged":
        names = [f"flash_attn_paged_{fam}_gfx1250" for fam in ("a16w16", "a8w8")]
    else:
        suffix = "varlen" if layout == "thd" else "batch"
        names = [
            f"flash_attn_{suffix}_a16w16_gfx1250",
            f"flash_attn_{suffix}_a8w8_gfx1250",
        ]
    origs = {n: getattr(fk, n) for n in names}
    calls = {"n": 0}

    def _make_spy(fn):
        def _spy(*a, **kw):
            calls["n"] += 1
            return fn(*a, **kw)

        return _spy

    for n, fn in origs.items():
        setattr(fk, n, _make_spy(fn))
    try:
        yield calls
    finally:
        for n, fn in origs.items():
            setattr(fk, n, fn)
    assert calls["n"] > 0, (
        f"m32x8 kernel ({names}) never dispatched for layout={layout}; the call fell "
        f"through to another backend. Run with AITER_ENABLE_EXPERIMENTAL=1 and a "
        f"routed hdim (D_qk in 64/128/192/256, D_v in 64/128)."
    )


# ============================================================================
# Roofline helpers
# ============================================================================


def _attended_pairs(sq, sk, causal, window):
    """(query, key) pairs inside the bottom-right aligned band, matching
    ``_local_mask``/``_effective_window`` in test_flydsl_mha_fwd.py: query ``s`` attends
    ``s + (sk - sq) - left <= j <= s + (sk - sq) + right``, where ``-1`` is infinite
    on that side and ``causal`` pins ``right`` to 0."""
    left, right = window
    if causal:
        right = 0
    offset = sk - sq
    total = 0
    for s in range(sq):
        lo = 0 if left < 0 else max(0, s + offset - left)
        hi = sk - 1 if right < 0 else min(sk - 1, s + offset + right)
        if hi >= lo:
            total += hi - lo + 1
    return total


def _fwd_flops(B, sq, sk, Hq, d_qk, d_v, causal, window=(-1, -1)):
    """Forward FLOPs: QK^T + PV, counting only the pairs the mask geometry attends.
    Halving sq*sk is wrong whenever sq != sk or a finite window is set."""
    return B * Hq * 2 * _attended_pairs(sq, sk, causal, window) * (d_qk + d_v)


def _fwd_bytes(B, sq, sk, Hq, Hkv, d_qk, d_v, lse, in_esize=2, out_esize=2):
    """HBM traffic: read Q/K/V at ``in_esize`` B/elem, write O at ``out_esize``;
    +LSE (fp32 = 4B) when returned. The 8-bit kernels read 1B inputs but still
    write a 2B O, so the two sizes are tracked apart."""
    total_q = B * sq
    total_k = B * sk
    q_elems = total_q * Hq * d_qk
    k_elems = total_k * Hkv * d_qk
    v_elems = total_k * Hkv * d_v
    in_elems = q_elems + k_elems + v_elems
    out_elems = total_q * Hq * d_v
    nbytes = in_elems * in_esize + out_elems * out_esize
    if lse:
        nbytes += total_q * Hq * 4
    return nbytes


def _tflops(flop, ms):
    return float("inf") if ms <= 0 else flop / ms / 1e9


def _tbps(nbytes, ms):
    return float("inf") if ms <= 0 else nbytes / ms / 1e9


def _make_sink(nheads_q, device):
    """Per-head fp32 sink logits (scaled-score domain), spread across heads."""
    return torch.linspace(-2.0, 5.0, nheads_q, dtype=torch.float32, device=device)


# ============================================================================
# Case runner
# ============================================================================


def run_perf(case, warmup, repeat, fix_init=None):
    """Build bf16 inputs for one case, time the kernel, return a summary row.

    ``case`` keys: layout, B, sq, sk, Hq, Hkv, d_qk, d_v, causal, lse, window, sink.
    ``fix_init``: None -> random-normal q/k/v; a float -> every q/k/v element set
    to that constant. A constant fill keeps the operand bits from toggling, so the
    data buses draw little dynamic power and the clock does not throttle -- a
    stable, data-independent perf ceiling (vs random, whose bit flips can pull
    clocks down).
    """
    from aiter.ops.mha import flash_attn_func, flash_attn_varlen_func

    device = torch.device("cuda")
    torch.manual_seed(42)

    layout = case["layout"]
    B, sq, sk = case["B"], case["sq"], case["sk"]
    Hq = case["Hq"]
    Hkv = case.get("Hkv") or Hq
    d_qk = case.get("d_qk", DEFAULT_HDIM_QK)
    d_v = case.get("d_v", DEFAULT_HDIM_V)
    causal = case.get("causal", False)
    lse = case.get("lse", False)
    window = tuple(case.get("window", (-1, -1)))
    sink = case.get("sink", False)

    assert Hq % Hkv == 0, f"nheads_q={Hq} must be a multiple of nheads_kv={Hkv}"
    dtype_name = case.get("dtype", "bf16")
    dtype = _DTYPES[dtype_name]

    # Always measure OUR m32x8 kernel, so experimental is always ON: the PR3039
    # gfx1250 varlen ASM gate in mha.py owns 128/128 and 192/128 unless experimental
    # yields them to FlyDSL, and the FlyDSL router only takes 256 when experimental.
    os.environ["AITER_ENABLE_EXPERIMENTAL"] = "1"

    scale = 1.0 / math.sqrt(d_qk)
    sink_t = _make_sink(Hq, device) if sink else None

    if layout == "thd":
        total_q, total_k = B * sq, B * sk
        q = _randn((total_q, Hq, d_qk), dtype, device, fix_init)
        k = _randn((total_k, Hkv, d_qk), dtype, device, fix_init)
        v = _randn((total_k, Hkv, d_v), dtype, device, fix_init)
        cu_q = torch.arange(0, (B + 1) * sq, sq, dtype=torch.int32, device=device)
        cu_k = torch.arange(0, (B + 1) * sk, sk, dtype=torch.int32, device=device)

        def _run():
            return flash_attn_varlen_func(
                q,
                k,
                v,
                cu_q,
                cu_k,
                sq,
                sk,
                softmax_scale=scale,
                causal=causal,
                window_size=window,
                return_lse=lse,
                sink_ptr=sink_t,
            )

    elif layout == "bshd":
        q = _randn((B, sq, Hq, d_qk), dtype, device, fix_init)
        k = _randn((B, sk, Hkv, d_qk), dtype, device, fix_init)
        v = _randn((B, sk, Hkv, d_v), dtype, device, fix_init)

        def _run():
            return flash_attn_func(
                q,
                k,
                v,
                softmax_scale=scale,
                causal=causal,
                window_size=window,
                return_lse=lse,
                sink_ptr=sink_t,
            )

    elif layout == "paged":
        from aiter.ops.flydsl.fmha_kernels import flydsl_flash_attn_paged_fwd

        page = case["page"]
        pages_per_seq = (sk + page - 1) // page
        num_blocks = pages_per_seq * B + 8
        q = _randn((B * sq, Hq, d_qk), dtype, device, fix_init)
        k = _randn((num_blocks, page, Hkv, d_qk), dtype, device, fix_init)
        v = _randn((num_blocks, page, Hkv, d_v), dtype, device, fix_init)
        # permuted, so a kernel that assumes sequential pages shows up here
        page_ids = (
            torch.randperm(num_blocks, device=device)
            .int()[: pages_per_seq * B]
            .contiguous()
        )
        cu_q = torch.arange(0, (B + 1) * sq, sq, dtype=torch.int32, device=device)
        kv_indptr = torch.arange(
            0, (B + 1) * pages_per_seq, pages_per_seq, dtype=torch.int32, device=device
        )
        last_lens = torch.full(
            (B,), sk - (pages_per_seq - 1) * page, dtype=torch.int32, device=device
        )

        def _run():
            return flydsl_flash_attn_paged_fwd(
                q,
                k,
                v,
                cu_q,
                kv_indptr,
                page_ids,
                kv_last_page_lens=last_lens,
                max_seqlen_q=sq,
                max_seqlen_k=sk,
                softmax_scale=scale,
                causal=causal,
                window_size=window,
                return_lse=lse,
                sink=sink_t,
            )

    else:
        raise ValueError(
            f"unknown layout {layout!r} (expected 'thd', 'bshd' or 'paged')"
        )

    with _verify_dispatch(layout):
        avg_ms = _time_fn(_run, warmup, repeat)
        _run()  # one more inside the spy to confirm dispatch

    flop = _fwd_flops(B, sq, sk, Hq, d_qk, d_v, causal, window)
    _in_esize = torch.empty((), dtype=dtype).element_size()
    _out_esize = 2 if dtype in _B8_DTYPES else _in_esize
    nbytes = _fwd_bytes(B, sq, sk, Hq, Hkv, d_qk, d_v, lse, _in_esize, _out_esize)
    avg_us = avg_ms * 1000
    tflops = _tflops(flop, avg_ms)
    tbps = _tbps(nbytes, avg_ms)

    _page = case.get("page")
    tag = (
        f"{layout} B={B} H={Hq}/{Hkv} d={d_qk}/{d_v} sq={sq} sk={sk} "
        f"causal={causal} lse={lse} window={window} sink={sink}"
        + (f" page={_page}" if _page else "")
    )
    print(
        f"  [{tag}] avg: {avg_ms:.3f}ms ({avg_us:.1f} us)  "
        f"{tflops:.1f} TFLOPS  {tbps:.1f} TB/s"
    )

    return {
        "id": case.get("id", ""),
        "layout": layout,
        "B": B,
        "Hq": Hq,
        "Hkv": Hkv,
        "d_qk": d_qk,
        "d_v": d_v,
        "sq": sq,
        "sk": sk,
        "dtype": dtype_name,
        "page": case.get("page", ""),
        "causal": causal,
        "lse": lse,
        "window": str(window),
        "sink": sink,
        "us": round(avg_us, 2),
        "TFLOPS": round(tflops, 2),
        "TB/s": round(tbps, 2),
    }


# ============================================================================
# Predefined cases — seqlen spans tiny..2^17, with odd (non-power-of-two) lengths
# sprinkled in. Every base shape below is replayed at each (D_qk, D_v) pair.
# ============================================================================

_BASE_CASES = [
    # --- thd (varlen) ---
    {
        "layout": "thd",
        "B": 1,
        "sq": 128,
        "sk": 128,
        "Hq": 8,
        "desc": "tiny square, single tile",
    },
    {
        "layout": "thd",
        "B": 1,
        "sq": 341,
        "sk": 341,
        "Hq": 8,
        "desc": "odd single-tile-ish square",
    },
    {
        "layout": "thd",
        "B": 2,
        "sq": 713,
        "sk": 713,
        "Hq": 16,
        "causal": True,
        "desc": "odd multi-tile, causal, multi-batch",
    },
    {
        "layout": "thd",
        "B": 1,
        "sq": 4095,
        "sk": 4095,
        "Hq": 16,
        "Hkv": 4,
        "causal": True,
        "desc": "odd 4k, causal, GQA 4x",
    },
    {"layout": "thd", "B": 1, "sq": 1, "sk": 4096, "Hq": 8, "desc": "decode-like sq=1"},
    {
        "layout": "thd",
        "B": 1,
        "sq": 897,
        "sk": 4097,
        "Hq": 8,
        "causal": True,
        "desc": "odd sq!=sk, causal (chunked-prefill-like)",
    },
    {
        "layout": "thd",
        "B": 1,
        "sq": 2048,
        "sk": 2048,
        "Hq": 8,
        "lse": True,
        "desc": "return_lse",
    },
    {
        "layout": "thd",
        "B": 1,
        "sq": 2048,
        "sk": 2048,
        "Hq": 8,
        "window": (256, 256),
        "desc": "sliding window (256,256)",
    },
    {
        "layout": "thd",
        "B": 1,
        "sq": 2048,
        "sk": 2048,
        "Hq": 8,
        "sink": True,
        "desc": "attention sink",
    },
    {
        "layout": "thd",
        "B": 1,
        "sq": 131071,
        "sk": 131071,
        "Hq": 4,
        "Hkv": 1,
        "causal": True,
        "desc": "odd ~2^17 long-context, causal, MQA",
    },
    {
        "layout": "thd",
        "B": 4,
        "sq": 16384,
        "sk": 16384,
        "Hq": 8,
        "causal": True,
        "desc": "16k square, causal, multi-batch (Hq==Hkv)",
    },
    {
        "layout": "thd",
        "B": 4,
        "sq": 65536,
        "sk": 65536,
        "Hq": 8,
        "causal": True,
        "desc": "64k square, causal, multi-batch (Hq==Hkv)",
    },
    # --- bshd (batch) ---
    {
        "layout": "bshd",
        "B": 2,
        "sq": 512,
        "sk": 512,
        "Hq": 8,
        "desc": "square, multi-batch",
    },
    {
        "layout": "bshd",
        "B": 1,
        "sq": 4095,
        "sk": 4095,
        "Hq": 8,
        "causal": True,
        "desc": "odd 4k, causal",
    },
    {
        "layout": "bshd",
        "B": 2,
        "sq": 1024,
        "sk": 1024,
        "Hq": 32,
        "Hkv": 8,
        "causal": True,
        "desc": "GQA 4x, causal",
    },
    {
        "layout": "bshd",
        "B": 1,
        "sq": 2048,
        "sk": 2048,
        "Hq": 8,
        "lse": True,
        "desc": "return_lse",
    },
    {
        "layout": "bshd",
        "B": 1,
        "sq": 2048,
        "sk": 2048,
        "Hq": 8,
        "window": (128, 0),
        "desc": "causal-shaped window (128,0)",
    },
    {
        "layout": "bshd",
        "B": 1,
        "sq": 2048,
        "sk": 2048,
        "Hq": 8,
        "sink": True,
        "desc": "attention sink",
    },
    {
        "layout": "bshd",
        "B": 1,
        "sq": 32769,
        "sk": 32769,
        "Hq": 8,
        "causal": True,
        "desc": "odd long-context, causal",
    },
    # 1024 WGs (4 waves at 1 WG/CU) each running a single KV tile, so the row is
    # almost entirely per-WG prologue + epilogue. Pair it with sk=2048 at the same
    # grid to separate the fixed cost from the steady state.
    {
        "layout": "bshd",
        "B": 4,
        "sq": 8192,
        "sk": 128,
        "Hq": 8,
        "desc": "1024 WGs x 1 KV tile, per-WG fixed cost",
    },
]

# Replay every base shape at each supported (D_qk, D_v) pair, set explicitly on each.
# New pairs are APPENDED so existing case ids never shift: with N = len(_BASE_CASES),
# 128/128 = [0, N), 192/128 = [N, 2N), 256/128 = [2N, 3N), 64/64 = [3N, 4N).
# A new _BASE_CASE is likewise appended, which keeps the 128/128 ids but shifts the
# three blocks above it by one per case added.
# 64/64 is the GPT-OSS-120b geometry (head_dim 64 for Q, K and V).
_HDIM_PAIRS = ((128, 128), (192, 128), (256, 128), (64, 64))
CASES = [
    dict(_c, d_qk=_dqk, d_v=_dv) for _dqk, _dv in _HDIM_PAIRS for _c in _BASE_CASES
]
# bf8 twins of every case, appended so the existing ids never move (case 10 is the
# standing perf reference). Only the matched bf8+bf8 pair is listed; other dtypes
# stay opt-in through -d.
CASES += [dict(_c, dtype="bf8") for _c in CASES]

# Paged KV, appended last so every id above keeps its number. pow2 hdim only (192 would
# split K into two gather segments against a single-segment V, so the halves disagree on
# tensorcnt).
_PAGED_BASE = [
    {
        "layout": "paged",
        "B": 1,
        "sq": 4096,
        "sk": 4096,
        "Hq": 8,
        "Hkv": 8,
        "causal": True,
        "desc": "4k causal, single batch",
    },
    {
        "layout": "paged",
        "B": 4,
        "sq": 4096,
        "sk": 4096,
        "Hq": 8,
        "Hkv": 8,
        "causal": True,
        "desc": "4k causal, multi-batch (paged analogue of case 10)",
    },
    {
        "layout": "paged",
        "B": 4,
        "sq": 4096,
        "sk": 4096,
        "Hq": 16,
        "Hkv": 2,
        "causal": True,
        "desc": "4k causal, GQA 8x",
    },
    {
        "layout": "paged",
        "B": 1,
        "sq": 897,
        "sk": 4097,
        "Hq": 8,
        "Hkv": 8,
        "causal": True,
        "desc": "odd sq!=sk, causal (chunked-prefill-like)",
    },
    {
        "layout": "paged",
        "B": 2,
        "sq": 2048,
        "sk": 2048,
        "Hq": 8,
        "Hkv": 8,
        "causal": False,
        "desc": "2k non-causal",
    },
]
CASES += [
    dict(_c, d_qk=_d, d_v=_d, page=_p)
    for _p in (1, 16, 1024)
    for _d in (128, 64)
    for _c in _PAGED_BASE
]

# Long-context paged, appended after the block above so those ids do not move either.
# d128 only and narrower heads on the longest shapes, to keep the pool affordable: at
# page_size 1 a 2^17 sequence is ~131k blocks. The short-q/long-kv rows are the shape
# prefix caching actually produces.
_PAGED_LARGE = [
    {
        "layout": "paged",
        "B": 4,
        "sq": 16384,
        "sk": 16384,
        "Hq": 8,
        "Hkv": 8,
        "causal": True,
        "desc": "16k causal, multi-batch (paged case 10)",
    },
    {
        "layout": "paged",
        "B": 1,
        "sq": 65536,
        "sk": 65536,
        "Hq": 4,
        "Hkv": 1,
        "causal": True,
        "desc": "64k causal, MQA long context",
    },
    {
        "layout": "paged",
        "B": 1,
        "sq": 131071,
        "sk": 131071,
        "Hq": 4,
        "Hkv": 1,
        "causal": True,
        "desc": "odd ~2^17 causal, MQA long context",
    },
    {
        "layout": "paged",
        "B": 1,
        "sq": 897,
        "sk": 65537,
        "Hq": 8,
        "Hkv": 8,
        "causal": True,
        "desc": "short q into a long cache (prefix caching)",
    },
    {
        "layout": "paged",
        "B": 8,
        "sq": 1,
        "sk": 32768,
        "Hq": 8,
        "Hkv": 1,
        "causal": True,
        "desc": "decode-shaped q=1 into a long cache",
    },
]
CASES += [
    dict(_c, d_qk=128, d_v=128, page=_p) for _p in (1, 16, 1024) for _c in _PAGED_LARGE
]
# 8-bit paged, appended last so every id above keeps its number. The bf8 duplication
# above runs before the paged blocks exist, so these would otherwise be bf16 only.
CASES += [dict(_c, dtype="bf8") for _c in CASES if _c["layout"] == "paged"]

for _i, _c in enumerate(CASES):
    _c["id"] = _i


# Q/K/V element type. 8-bit routes to the a8w8 sibling kernel; Q, K and V share one
# type (softmax P is bf8 and the output stays bf16 regardless).
_DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "bf8": torch.float8_e5m2,
    "fp8": torch.float8_e4m3fn,
}
_B8_DTYPES = (torch.float8_e5m2, torch.float8_e4m3fn)


def _randn(shape, dtype, device, fix_init=None):
    """``randn`` (or a constant fill) in ``dtype``; 8-bit draws in fp32 and rounds,
    since neither randn nor fill_ is available for it. The 0.3 keeps the draw inside
    the 8-bit range so the measurement is not dominated by saturated values."""
    if fix_init is not None:
        return torch.full(shape, fix_init, dtype=torch.float32, device=device).to(dtype)
    t = torch.randn(*shape, dtype=torch.float32, device=device)
    return (t * 0.3).to(dtype) if dtype in _B8_DTYPES else t.to(dtype)


def _print_case_list():
    rows = [
        {
            "id": c["id"],
            "layout": c["layout"],
            "B": c["B"],
            "Hq": c["Hq"],
            "Hkv": c.get("Hkv") or c["Hq"],
            "d_qk": c.get("d_qk", DEFAULT_HDIM_QK),
            "d_v": c.get("d_v", DEFAULT_HDIM_V),
            "sq": c["sq"],
            "sk": c["sk"],
            "page": c.get("page", ""),
            "causal": c.get("causal", False),
            "lse": c.get("lse", False),
            "window": str(tuple(c.get("window", (-1, -1)))),
            "sink": c.get("sink", False),
            "dtype": c.get("dtype", "bf16"),
            "desc": c.get("desc", ""),
        }
        for c in CASES
    ]
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))


def _parse_window(s):
    if s is None:
        return (-1, -1)
    parts = [int(x) for x in s.split(",")]
    assert len(parts) == 2, f"--window expects 'left,right', got {s!r}"
    return (parts[0], parts[1])


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="Perf-only benchmark for the FlyDSL m32x8 MHA kernel (gfx1250, "
        "bf16).\nNo reference / no correctness check.",
    )
    parser.add_argument(
        "--layout",
        choices=["thd", "bshd", "paged"],
        default="thd",
        help="Layout for detailed-args mode (default thd).",
    )
    parser.add_argument(
        "-p",
        "--page-size",
        type=int,
        default=1,
        help="KV cache page size for --layout paged (default 1).",
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=str,
        choices=sorted(_DTYPES),
        default=None,
        help=(
            "Q/K/V element type; 8-bit runs the a8w8 kernel. Overrides the\n"
            "        dtype each selected case carries, which is bf16 unless the\n"
            "        case says otherwise.\n        e.g.: -d bf8"
        ),
    )
    parser.add_argument("-b", "--batch", type=int, default=1, help="Batch size.")
    parser.add_argument(
        "-sq",
        "--seqlen_q",
        type=int,
        default=None,
        help="Query seqlen. Setting -sq and -sk triggers detailed mode.",
    )
    parser.add_argument(
        "-sk",
        "--seqlen_kv",
        type=int,
        default=None,
        help="Key/value seqlen. Setting -sq and -sk triggers detailed mode.",
    )
    parser.add_argument("-nh", "--nheads", type=int, default=8, help="Query heads.")
    parser.add_argument(
        "-nhkv",
        "--nheads_kv",
        type=int,
        default=None,
        help="KV heads (GQA). Must divide --nheads. Default = --nheads.",
    )
    parser.add_argument(
        "-dqk",
        "--hdim_qk",
        type=int,
        default=DEFAULT_HDIM_QK,
        help="Head dim of q/k (only 128 supported for now).",
    )
    parser.add_argument(
        "-dv",
        "--hdim_v",
        type=int,
        default=DEFAULT_HDIM_V,
        help="Head dim of v (only 128 supported for now).",
    )
    parser.add_argument("-c", "--causal", action="store_true", help="Causal mask.")
    parser.add_argument("-l", "--lse", action="store_true", help="Return LSE.")
    parser.add_argument(
        "--window",
        type=str,
        default=None,
        help="Sliding window 'left,right' (default full attention).",
    )
    parser.add_argument("-s", "--sink", action="store_true", help="Attention sink.")
    parser.add_argument(
        "--case",
        type=int,
        nargs="+",
        default=None,
        help="Run predefined case id(s), e.g. --case 0 4.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List predefined cases and exit (no execution).",
    )
    parser.add_argument(
        "--warmup", type=int, default=2, help="Warmup iters (default 2)."
    )
    parser.add_argument(
        "--repeat", type=int, default=5, help="Timed iters (default 5)."
    )
    parser.add_argument(
        "--fix-init",
        type=float,
        nargs="?",
        const=0.25,
        default=None,
        metavar="VALUE",
        help="Fill q/k/v with a constant. Without this flag the inputs are "
        "random normal. Bare --fix-init uses 0.25; --fix-init VALUE uses VALUE. "
        "A constant fill stops the operand buses toggling, so the clock does not "
        "throttle -- a stable, data-independent perf ceiling.",
    )
    args = parser.parse_args()

    if args.list:
        _print_case_list()
        return

    # Import aiter only now — kept out of the module top so --list / --help don't
    # pay the JIT module build/load cost.
    import aiter
    from aiter.jit.core import is_experimental_enabled

    if aiter.get_gfx() != "gfx1250":
        print(f"Skipping: perf test requires gfx1250 (current: {aiter.get_gfx()})")
        sys.exit(0)

    # The m32x8 path is gated behind experimental (forced on at module top); without it
    # the public wrappers silently run CK, and the varlen router hands d128/d192 to the
    # prefill ASM kernel instead. Assert the invariant held in case the env was clobbered
    # after import.
    assert (
        is_experimental_enabled()
    ), "AITER_ENABLE_EXPERIMENTAL must be enabled for the m32x8 path"

    if args.case is not None:
        selected = []
        for cid in args.case:
            assert 0 <= cid < len(CASES), f"--case {cid} out of range [0,{len(CASES)})"
            c = CASES[cid]
            selected.append(dict(c, dtype=args.dtype) if args.dtype else c)
    elif args.seqlen_q is not None and args.seqlen_kv is not None:
        Hkv = args.nheads_kv if args.nheads_kv is not None else args.nheads
        selected = [
            {
                "layout": args.layout,
                "B": args.batch,
                "sq": args.seqlen_q,
                "sk": args.seqlen_kv,
                "Hq": args.nheads,
                "Hkv": Hkv,
                "d_qk": args.hdim_qk,
                "d_v": args.hdim_v,
                "causal": args.causal,
                "lse": args.lse,
                "window": _parse_window(args.window),
                "sink": args.sink,
                "dtype": args.dtype or "bf16",
                "page": args.page_size,
            }
        ]
    else:
        parser.error(
            "nothing to run: pass --case ID [ID ...], or detailed args including "
            "both -sq and -sk (see --help). Use --list to see predefined cases."
        )

    init_desc = "random" if args.fix_init is None else f"fixed={args.fix_init}"
    print("=" * 70)
    _dts = sorted({c.get("dtype", "bf16") for c in selected})
    print(f"FlyDSL m32x8 MHA perf (gfx1250, {'/'.join(_dts)}, init={init_desc})")
    print("=" * 70)

    rows = []
    failed = []
    for case in selected:
        try:
            rows.append(run_perf(case, args.warmup, args.repeat, args.fix_init))
        except Exception as e:  # noqa: BLE001 - per-case guard, continue suite
            failed.append(case.get("id", "?"))
            print(f"  [id={case.get('id', '?')} {case['layout']}] ERROR: {e}")
            import traceback

            traceback.print_exc()

    if rows:
        df = pd.DataFrame(rows)
        aiter.logger.info("flydsl_mha_perf summary:\n%s", df.to_string(index=False))

    if failed:
        # Includes the dispatch assertion, so a silent fall-through to CK fails the run.
        print(f"FAILED {len(failed)}/{len(selected)} case(s): {failed}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
