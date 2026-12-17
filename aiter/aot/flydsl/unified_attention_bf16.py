#!/usr/bin/env python3

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""AOT pre-compilation for the gfx950 FlyDSL BF16 unified attention (MiMo).

``unified_attention_flydsl`` derives its kernels from the call's shapes: the
query length, power-of-two buckets of the batch and of its query blocks, the
planner's block size, whether CTAs pair, and the reducer's partition count:
``max_seqlen_k`` in 256-token steps, capped at the device's CU count, which the
reducer launcher keeps exact up to 64 and rounds up to a power of two above.
A serving process therefore JIT-compiles a new kernel whenever traffic reaches
a new combination. This module replays the router itself on FakeTensors inside
:func:`aiter.aot.flydsl.dry_run.dry_run` (see ``replay.py``) for each geometry
in ``DEFAULT_SHAPES``, over a grid of batch sizes, query token counts, KV
lengths and supported CU counts, so the heuristics stay the router's own and
changing them needs no AOT change.

A job is one slice of that grid; its ``m`` indexes the slice's points
(``_points``). ``SCAN_ARCHS`` has every point identified without compiling
and one point per new set of kernels replayed for real.

This module is deliberately not in the wheel build's module list, so
installing an ordinary Aiter wheel gives a serving process no warm coverage
for these routes: it JIT-compiles as traffic reaches new combinations. A
deployment that wants them warm runs this module itself and ships the
resulting cache. That is a choice about build cost, not an oversight.
``DEFAULT_SHAPES`` crosses both CU counts, both page sizes, every sink dtype,
full and windowed attention and all three KV modes, which is far more than any
one deployment uses, and the grid of points under each is what makes the build
expensive. Narrow it with ``--shape``, ``--cu-num``, ``--scale`` and
``--max-tokens`` to the geometries actually served; a single shape at a single
CU count is a small fraction of the default. Note that ``--check`` re-derives
every key and so costs about as much as building, which makes it a gate rather
than a quick probe.

Usage:
    python -m aiter.aot.flydsl.unified_attention_bf16             # DEFAULT_SHAPES
    python -m aiter.aot.flydsl.unified_attention_bf16 --shape 64:1:127:f32
    python -m aiter.aot.flydsl.unified_attention_bf16 --check
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import os
import sys

from aiter.aot.flydsl import replay as _replay
from aiter.aot.flydsl.common import dedupe_jobs

LABEL = "UNIFIED_ATTENTION_BF16"
# No tuned table: the jobs come from DEFAULT_SHAPES or --shape.
DEFAULT_CSVS: list[str] = []
AOT_ARCH_DEFAULT = "gfx950"
SCAN_ARCHS = ("gfx950",)
# gfx950 serving parts: MI350P and the 256-CU MI350X/MI355X. Compute partitions
# report other CU counts and have no prebuilt artifacts, so they build at their
# first launch; add their counts here to cover them.
_CU_NUMS = (128, 256)
_HEAD_DIM, _VALUE_DIM, _GQA = 192, 128, 16
_SINK_DTYPES = ("f32", "bf16", "f16")
# A shape's ``kv`` field names a cache dtype and a compute mode together, which
# is how a deployment asks for them, but they are two separate things: there is
# no third cache dtype. "fp8_mfma" is the FP8 cache plus the opt-in E4M3-MFMA
# compute mode, which is a distinct kernel and experimental: its E4M3 P can
# empty a sharply attending row, which ``aiter.ops.flydsl.unified_attention_bf16``
# states as a contract. It is therefore not prebuilt by default; a deployment
# that exports the flag must ask for it with ``--shape ...:fp8_mfma``, or its
# first launch compiles.
_KV_MODES = {
    # spelling: (cache dtype, native E4M3 QK and PV)
    "bf16": ("bf16", False),
    "fp8": ("fp8", False),
    "fp8_mfma": ("fp8", True),
}
_KV_SPELLINGS = tuple(_KV_MODES)
_DEFAULT_KV_SPELLINGS = ("bf16", "fp8")
# The compute mode only reaches a kernel through the optimized varlen route, so
# a shape that cannot select that route cannot express it (see parse_shape).
_NATIVE_FP8_PAGE = 128
_NATIVE_FP8_KV_HEADS = 1
# The route is tuned for, and taken only on, a part with this many CUs.
_NATIVE_FP8_CU_NUM = 256
_FP8_MFMA_ENV = "AITER_UNIFIED_ATTN_FLYDSL_FP8_MFMA"
# Geometries to pre-compile, per model: (page size, KV heads per rank, left
# window or 0 for full attention, sink dtype or None, KV cache dtype).
DEFAULT_SHAPES = {
    "mimo_v2": [
        (page, 1, window, sink, kv)
        for kv in _DEFAULT_KV_SPELLINGS
        for page in (64, 128)
        for window, sink in ((0, None), (127, "f32"))
    ],
}
# The largest query token count of a varlen call (the engine's batched-token
# budget).
DEFAULT_MAX_TOKENS = 32768


def _partition_contexts(cu_num: int) -> tuple[int, ...]:
    """One KV length per reducer variant on ``cu_num`` CUs, as
    ``launch_pa_decode_ps_reduce`` rounds the partition count.

    ``4095`` keeps the generic-varlen side of the optimized route's 4096-token
    threshold covered, and the final long context exercises the CU-count cap
    and CTA pairing.
    """
    from aiter.ops.flydsl.kernels.pa_decode_reduce import REGISTER_PARTITIONS

    first = {}
    for p in range(1, cu_num + 1):
        rounded = p
        if p > REGISTER_PARTITIONS:
            rounded = min(cu_num, 1 << (p - 1).bit_length())
        first.setdefault(rounded, p)
    return (*(256 * p for p in first.values()), 4095, 262144)


def _batches(kv_heads: int, dense: bool, cu_num: int) -> tuple[int, ...]:
    """Batch sizes to replay. ``dense``: every batch up to 64 (the reducer's
    group count follows batch x query rows), else 1..3. Then each power of two
    and its successor up to the router's limit, and the batch from which the
    plan gives each sequence one slot."""
    from aiter.ops.flydsl.unified_attention_bf16 import _MAX_BATCH

    sizes = set(range(1, 65 if dense else 4))
    for bit in range(1, _MAX_BATCH.bit_length()):
        sizes |= {1 << bit, (1 << bit) + 1}
    full = -(-2 * cu_num // kv_heads)
    sizes |= {full - 1, full}
    return tuple(sorted(s for s in sizes if s <= _MAX_BATCH))


def _varlen_tokens(num_seqs: int, max_tokens: int) -> list[int]:
    """Query token counts at which a varlen batch's query blocks (one per 16
    tokens, plus one per sequence) cross each power of two, on either side.
    A count must not make the batch uniform (all sequences 1..8 tokens)."""
    tokens = set()
    for bit in range(17):
        edge = 16 * ((1 << bit) - num_seqs)
        tokens |= {edge, edge + 1}
    tokens.add(max_tokens)
    return sorted(
        t for t in tokens if num_seqs < t <= max_tokens and (num_seqs > 1 or t > 8)
    )


def _varlen_token_counts(num_seqs: int, max_tokens: int) -> list[int]:
    """``_varlen_tokens``, or one padded count when the budget is the smaller.

    A serving engine hands over its whole metadata buffer even when it has
    fewer query tokens than rows; the surplus rows are empty. The query-block
    map is compiled per row count, so a batch size left with no count at all
    would leave that kernel missing for every batch of that size. Both the
    full-attention and the sliding-window job lists go through here, because
    an engine pads either one.
    """
    return _varlen_tokens(num_seqs, max_tokens) or [max_tokens]


def _contexts(window: int, min_context: int, cu_num: int) -> tuple[int, ...]:
    if window:
        # A window launch is independent of the KV length.
        return (min_context,)
    return tuple(
        sorted(
            {c for c in _partition_contexts(cu_num) if c >= min_context} | {min_context}
        )
    )


@functools.cache
def _points(
    route: str,
    window: int,
    query_length: int,
    batches: tuple,
    tokens: int | None,
    max_tokens: int,
    cu_num: int,
) -> tuple[tuple[int, int, int, int], ...]:
    """(num_seqs, num_tokens, max_seqlen_q, max_seqlen_k) of each point.
    Varlen points take every ``_varlen_tokens`` count, or only ``tokens``."""
    points = []
    for s in batches:
        if route == "uniform":
            for c in _contexts(window, query_length, cu_num):
                points.append((s, s * query_length, query_length, c))
            continue
        for t in _varlen_token_counts(s, max_tokens):
            if tokens is not None and t != tokens:
                continue
            # One long sequence, the rest a token each, or all of them one
            # token and the surplus rows empty.
            q = max(1, t - s + 1)
            for c in _contexts(window, q, cu_num):
                points.append((s, t, q, c))
    return tuple(points)


def _job_points(job: dict) -> tuple:
    return _points(
        job["route"],
        job["window"],
        job["query_length"],
        job["batches"],
        job["tokens"],
        job["max_tokens"],
        job["cu_num"],
    )


@contextlib.contextmanager
def _fp8_mfma_env(enabled: bool):
    """Pin ``AITER_UNIFIED_ATTN_FLYDSL_FP8_MFMA`` for one replay, then restore it.

    The router reads the flag per call, so each replay pins it to its own mode:
    a default job clears an inherited setting as much as an opt-in job sets one.
    Otherwise a prebuild started with the flag exported would build the E4M3-MFMA
    kernel twice and ship no default optimized executable. Worker processes run
    jobs of mixed ``kv`` in one interpreter.
    """
    previous = os.environ.get(_FP8_MFMA_ENV)
    if enabled:
        os.environ[_FP8_MFMA_ENV] = "1"
    else:
        os.environ.pop(_FP8_MFMA_ENV, None)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(_FP8_MFMA_ENV, None)
        else:
            os.environ[_FP8_MFMA_ENV] = previous


def parse_shape(spec: str) -> tuple[int, int, int, str | None, str]:
    """``"page:kv_heads[:window[:sink[:kv]]]"`` -> ``(page, kv_heads, window,
    sink, kv)``, ``kv`` "bf16" (default), "fp8" or "fp8_mfma"."""
    parts = spec.strip().split(":")
    if not 2 <= len(parts) <= 5:
        # Declining a surplus field rather than dropping it: a sixth field is a
        # misunderstanding of the format, and silently building the shape the
        # caller did not ask for is worse than refusing.
        raise ValueError(
            f"shape takes page:kv_heads[:window[:sink[:kv]]], got {len(parts)} "
            f"fields in {spec!r}"
        )
    page, kv_heads = int(parts[0]), int(parts[1])
    window = int(parts[2]) if len(parts) > 2 else 0
    sink = parts[3] if len(parts) > 3 and parts[3] not in ("", "none") else None
    kv = parts[4] if len(parts) > 4 else "bf16"
    if sink is not None and sink not in _SINK_DTYPES:
        raise ValueError(f"sink dtype must be one of {_SINK_DTYPES}, got {sink!r}")
    if kv not in _KV_MODES:
        raise ValueError(f"KV mode must be one of {_KV_SPELLINGS}, got {kv!r}")
    if _KV_MODES[kv][1] and (
        page != _NATIVE_FP8_PAGE
        or kv_heads != _NATIVE_FP8_KV_HEADS
        or window
        or sink is not None
    ):
        # The flag would be set for a replay that cannot reach the optimized
        # route, so the job would build the ordinary kernel under an opt-in name
        # and ship nothing extra. Refusing says so instead of pretending. Full
        # attention with a sink is in the list because it builds no varlen jobs
        # at all, which is where the route lives.
        raise ValueError(
            f"{kv!r} needs the optimized varlen route: page "
            f"{_NATIVE_FP8_PAGE}, {_NATIVE_FP8_KV_HEADS} KV head, full "
            f"attention and no sink, got page {page}, {kv_heads} KV "
            f"head{'' if kv_heads == 1 else 's'}, "
            f"{f'window {window}' if window else 'full attention'} and "
            f"{f'a {sink} sink' if sink else 'no sink'}"
        )
    return page, kv_heads, window, sink, kv


def jobs_for_shape(
    page: int,
    kv_heads: int,
    window: int,
    sink: str | None,
    scale: float,
    max_tokens: int,
    cu_num: int = _CU_NUMS[-1],
    kv: str = "bf16",
) -> list[dict]:
    """Jobs that together cover the router's uniform (1..8 queries per
    sequence) and varlen routes for one geometry. Without a window, a uniform
    job is one query length and batch over every KV length, a varlen job one
    batch and token count over the KV lengths; a window launch ignores the KV
    length, so its jobs span batches and token counts instead. Varlen full
    attention with sinks is declined by the router and has no jobs."""
    from aiter.ops.flydsl.unified_attention_bf16 import _MAX_QUERY_LENGTH

    base = {
        "gfx": AOT_ARCH_DEFAULT,
        "cu_num": cu_num,
        "page": page,
        "kv_heads": kv_heads,
        "window": window,
        "sink": sink,
        "scale": scale,
        "max_tokens": max_tokens,
        "kv": kv,
        "m_low": 0,
    }
    name = (
        f"ua_bf16_cu{cu_num}_p{page}_hkv{kv_heads}_"
        f"{f'sw{window}' if window else 'full'}_{sink or 'nosink'}"
        f"{'_kv' + kv if kv != 'bf16' else ''}"
    )
    slices = []
    dense = _batches(kv_heads, dense=True, cu_num=cu_num)
    for q in range(1, _MAX_QUERY_LENGTH + 1):
        if window:
            slices.append(("uniform", q, dense, None))
        else:
            slices += [("uniform", q, (s,), None) for s in dense]
    if window or sink is None:
        sparse = _batches(kv_heads, dense=False, cu_num=cu_num)
        if window:
            slices.append(("varlen", 0, sparse, None))
        else:
            slices += [
                ("varlen", 0, (s,), t)
                for s in sparse
                for t in _varlen_token_counts(s, max_tokens)
            ]
    jobs = []
    for route, q, batches, tokens in slices:
        job = {
            **base,
            "kernel_name": f"{name}_{route}{q or ''}",
            "route": route,
            "query_length": q,
            "batches": batches,
            "tokens": tokens,
        }
        points = _job_points(job)
        if points:
            # The job replays its last point, then scans the others.
            jobs.append({**job, "m": len(points) - 1})
    return jobs


def shape_jobs(
    shapes: dict[str, list] = DEFAULT_SHAPES,
    scale: float = _HEAD_DIM**-0.5,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    cu_nums: tuple[int, ...] = _CU_NUMS,
) -> list[dict]:
    jobs = []
    for entries in shapes.values():
        for page, kv_heads, window, sink, kv in entries:
            for cu_num in cu_nums:
                jobs += jobs_for_shape(
                    page, kv_heads, window, sink, scale, max_tokens, cu_num, kv
                )
    return dedupe_jobs(jobs)


def replay(job: dict) -> None:
    import torch

    from aiter.ops.flydsl import unified_attention_bf16

    # One replay worker can process jobs for both gfx950 CU counts.
    unified_attention_bf16._num_cu.cache_clear()

    num_seqs, num_tokens, max_q, max_k = _job_points(job)[job["m"]]
    page, kv_heads = job["page"], job["kv_heads"]
    heads = _GQA * kv_heads
    pages = -(-max_k // page)

    def empty(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device="cuda")

    sinks = None
    if job["sink"] is not None:
        sinks = empty(
            heads,
            dtype={
                "f32": torch.float32,
                "bf16": torch.bfloat16,
                "f16": torch.float16,
            }[job["sink"]],
        )
    window = job["window"]
    cache_dtype, native_fp8 = _KV_MODES[job.get("kv", "bf16")]
    kv_dtype, descale = torch.bfloat16, None
    if cache_dtype == "fp8":
        kv_dtype, descale = torch.float8_e4m3fn, empty(1, dtype=torch.float32)
    with _fp8_mfma_env(native_fp8):
        unified_attention_bf16.unified_attention_flydsl(
            empty(num_tokens, heads, _HEAD_DIM),
            empty(pages + 1, page, kv_heads, _HEAD_DIM, dtype=kv_dtype),
            empty(pages + 1, page, kv_heads, _VALUE_DIM, dtype=kv_dtype),
            empty(num_tokens, heads, _VALUE_DIM),
            empty(num_seqs + 1, dtype=torch.int32),
            max_q,
            empty(num_seqs, dtype=torch.int32),
            max_k,
            job["scale"],
            True,
            (window, 0) if window else (-1, -1),
            empty(num_seqs, pages, dtype=torch.int32),
            0,
            None,
            descale,
            descale,
            sinks=sinks,
        )


def describe(job: dict) -> str:
    num_seqs, num_tokens, max_q, max_k = _job_points(job)[job["m"]]
    return (
        f"{job['kernel_name']} cu_num={job['cu_num']} "
        f"seqs={num_seqs} tokens={num_tokens} "
        f"max_q={max_q} max_k={max_k}"
    )


def collect_jobs(_csv_paths: list[str], args: argparse.Namespace | None) -> list:
    scale = _HEAD_DIM**-0.5 if args is None else args.scale
    max_tokens = DEFAULT_MAX_TOKENS if args is None else args.max_tokens
    cu_nums = _CU_NUMS if args is None or not args.cu_num else tuple(args.cu_num)
    if args is None or not args.shape:
        return shape_jobs(scale=scale, max_tokens=max_tokens, cu_nums=cu_nums)
    try:
        shapes = {"cli": [parse_shape(spec) for spec in args.shape]}
        _check_native_cu_nums(shapes["cli"], cu_nums)
    except ValueError as error:
        print(f"Error: {error}")
        sys.exit(1)
    return shape_jobs(shapes, scale, max_tokens, cu_nums)


def _check_native_cu_nums(shapes: list[tuple], cu_nums: tuple[int, ...]) -> None:
    """Refuse a native FP8 shape no requested CU count can reach.

    parse_shape checks the geometry, but the route is also taken only on one
    CU count, and the jobs of a shape that cannot take it build the ordinary
    kernel under an opt-in name. The build would then report success having
    shipped no native executable at all.
    """
    native = [s for s in shapes if _KV_MODES[s[4]][1]]
    if native and _NATIVE_FP8_CU_NUM not in cu_nums:
        raise ValueError(
            f"{native[0][4]!r} needs the optimized varlen route, which runs "
            f"only on {_NATIVE_FP8_CU_NUM} CUs; asked to build for "
            f"{', '.join(str(c) for c in cu_nums)}"
        )


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be positive, got {value}")
    return value


def configure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cu-num",
        action="append",
        type=_positive_int,
        default=[],
        help="gfx950 CU count to compile, e.g. 64 or 32 for compute-partitioned "
        "parts; repeatable (default: 128 and 256)",
    )
    parser.add_argument(
        "--shape",
        action="append",
        default=[],
        help="page:kv_heads[:window[:sink[:kv]]]; kv is a cache dtype and "
        "compute mode together, one of bf16, fp8 or fp8_mfma (FP8 cache, "
        "native E4M3 MFMAs, optimized varlen route only); "
        "repeatable; replaces DEFAULT_SHAPES",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=_HEAD_DIM**-0.5,
        help="softmax scale the model passes (compiled into the kernels)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="largest query token count of a varlen call",
    )


def main() -> None:
    _replay.main(
        "aiter.aot.flydsl.unified_attention_bf16",
        "AOT pre-compile the gfx950 FlyDSL BF16 unified attention",
    )


if __name__ == "__main__":
    main()
