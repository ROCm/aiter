# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch for the gfx1250 MQA logits over paged MXFP4 keys."""

from __future__ import annotations

import functools
from collections.abc import Iterable
from typing import NamedTuple

import torch

from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.triton.attention import mqa_logits_mxfp4 as triton_op

from .comm_collectives_host_shared import launch_preloaded, preload_launcher
from .kernels.mqa_logits.mxfp4_paged_mqa_logits_gfx1250 import (
    BY_PAGES,
    BY_REQUEST,
    HEADS,
    MAX_ROWS,
    PAGE_BYTES,
    PAGE_KEYS,
    PASS_REQUESTS,
    PASSES,
    QUERY_BYTES,
    UNEVEN,
    make_mxfp4_paged_mqa_logits_kernel,
)
from .kernels.tensor_shim import current_stream_arg

# Of a launch that finds its pages with a prefix sum.
MAX_REQUESTS = PASSES[-1] * PASS_REQUESTS


@functools.cache
def _launchers(rows: int, split: int, device: int) -> dict:
    """The kernels for all numbers of requests, by their passes, one set for each
    *device*. They are built together: a later call can have more requests, and a graph
    capture must not compile."""
    launchers = {}
    for passes in PASSES if split != BY_REQUEST else PASSES[:1]:
        launch = make_mxfp4_paged_mqa_logits_kernel(rows, split, passes)
        # 5 addresses and the inverse, 5 sizes, 4 addresses, 3 strides, the grid.
        args = [*[0] * 5, *[1] * 5, *[0] * 4, *[1] * 5]
        preload_launcher(launch, *args, current_stream_arg())
        launchers[passes] = launch
    return launchers


def preload_mxfp4_paged_mqa_logits(
    rows: Iterable[int] = range(1, MAX_ROWS + 1), uneven: bool = True
) -> None:
    """Compile and load the kernels for all numbers of query rows a request in *rows* on
    the current device, else the first call with a number does it. *uneven*: also for
    ``starts``."""
    device = torch.cuda.current_device()
    for n in rows:
        _launchers(n, BY_REQUEST, device)
        _launchers(n, BY_PAGES, device)
        if uneven and n > 1:
            _launchers(n + n % 2, UNEVEN, device)


def _parts(requests: int) -> list[tuple[int, int]]:
    """As few ranges of at most MAX_REQUESTS requests as possible, nearly equal."""
    count = -(-requests // MAX_REQUESTS)
    return [(requests * i // count, requests * (i + 1) // count) for i in range(count)]


def _best_split(requests: int, rows: int, length: int) -> int:
    """``BY_PAGES`` pays from about 4,000 pages on: much faster if the lengths differ,
    a little slower if they are equal. A graph sees the lengths only in its replays."""
    long = length >= (16384 if rows > 2 else 32768) and requests * length >= 250_000
    return BY_PAGES if long and 3 <= requests <= MAX_REQUESTS else BY_REQUEST


def _grid(split: int, requests: int, rows: int, length: int) -> tuple[int, int, int]:
    """(grid x, grid y, ``2**32`` over the number of pieces, rounded up)."""
    waves, units = (rows + 1) // 2, get_cu_num()
    pages = -(-length // PAGE_KEYS)
    pieces = max(4, 12 // waves) * units  # 12 to 16 waves a compute unit
    if split != BY_REQUEST:
        # The last piece of a request is half empty on average. All pieces are fewer than
        # `pieces` and the requests together, and never more than the pages.
        pieces = max(1, pieces - (requests + 1) // 2)
        x, y = min(pieces + requests, requests * pages), 1
    else:
        # The start of a block takes as long as many pages. With one or two requests all
        # blocks work on the same rows, and fewer are faster.
        if requests <= 2 and waves <= 2:
            pieces = 8 // waves * units
        x = pieces = min(pages, max(1, pieces // requests))
        y = requests
    return x, y, -(-(1 << 32) // pieces)


def _fits(q, q_scale, kv_cache, weights, lengths, tables, length, out, starts, rows):
    """Types, layouts, sizes and alignment that the kernels need."""
    if not q.is_cuda or q.dim() != 4 or not 1 <= rows <= MAX_ROWS:
        return False
    if get_gfx_runtime() != "gfx1250" or min(*q.shape[:2], length) < 1:
        return False
    batch, per_batch = q.shape[:2]
    all_rows, device = batch * per_batch, torch.cuda.current_device()
    u8, i32, f32 = torch.uint8, torch.int32, torch.float32
    # (tensor, type, alignment of its address)
    given = [(q, u8, 16), (q_scale, u8, 4), (kv_cache, u8, 16), (weights, f32, 16)]
    given += [(lengths, i32, 4), (tables, i32, 4), (out, f32, 16)]
    if starts is not None:
        given.insert(0, (starts, i32, 4))
        if per_batch != 1 or starts.dim() != 1 or not starts.is_contiguous():
            return False
    for t, dtype, align in given:
        if t.dtype != dtype or t.get_device() != device or t.layout != torch.strided:
            return False
        if t.is_neg() or t.is_conj() or t.data_ptr() % align:
            return False
        if t is not out and torch._C._overlaps(t, out):
            return False
    if kv_cache.dim() != 4 or tables.dim() != 2 or out.dim() != 2:
        return False
    if not all(t.is_contiguous() for t in (q_scale, weights, lengths)):
        return False
    q_stride, page_stride, out_stride = q.stride(0), kv_cache.stride(0), out.stride(0)
    return (
        q.shape[2:] == (HEADS, 64)
        and q.stride()[2:] == (64, 1)
        and (per_batch == 1 or q.stride(1) == QUERY_BYTES)
        and QUERY_BYTES * per_batch <= q_stride <= 1 << 40
        and q_scale.shape == (batch, per_batch, HEADS, 4)
        and weights.shape == (all_rows, HEADS)
        and lengths.numel() in (batch, all_rows)
        and kv_cache.shape[1:] == (PAGE_KEYS, 1, PAGE_BYTES // PAGE_KEYS)
        and kv_cache.stride()[1:] == (PAGE_BYTES // PAGE_KEYS, kv_cache.stride(2), 1)
        and 1 <= kv_cache.shape[0] < 1 << 31
        and PAGE_BYTES <= page_stride <= 1 << 30
        and tables.shape[0] >= batch
        and 1 <= tables.shape[1] < 1 << 31
        and (tables.stride(1) == 1 or tables.shape[1] == 1)
        and tables.shape[1] <= tables.stride(0) < 1 << 31
        and out.shape[0] >= all_rows
        and out.shape[1] >= length
        and length <= 1 << 24  # products of pages and pieces have to fit in 32 bits
        and (out.stride(1) == 1 or out.shape[1] == 1)
        and length <= out_stride <= 1 << 28
        and q_stride % 16 == page_stride % 16 == out_stride % 4 == 0
    )


class Plan(NamedTuple):
    """How the kernels do a call."""

    requests: int
    rows: int  # of a request, the most of them if they differ
    split: int
    ranges: list[tuple[int, int]]  # requests of each launch
    starts: torch.Tensor | None  # first rows, if their requests share the loads


def plan_mxfp4_paged_mqa_logits(
    q,
    q_scale,
    kv_cache,
    weights,
    context_lens,
    block_tables,
    max_model_len,
    out,
    starts=None,
    rows_per_request=0,
) -> Plan | None:
    """How the kernels here do this call of :func:`mxfp4_paged_mqa_logits`, or None if they
    cannot."""
    if q.dim() != 4:
        return None
    requests, rows = q.shape[:2]
    mixed = starts is not None
    if mixed:
        uneven = starts.numel() - 1
        # Pays from two rows a request and about 8,000 pages a launch on. Not for a
        # graph: its replays can have more requests.
        if (
            2 <= rows_per_request <= MAX_ROWS
            and 0 < uneven <= 4 * MAX_REQUESTS
            and requests >= 2 * uneven
            and uneven // len(_parts(uneven)) * max_model_len >= 500_000
            and not torch.cuda.is_current_stream_capturing()
        ):
            requests, rows = uneven, rows_per_request
        else:
            starts = None
    ranges, split = [(0, requests)], _best_split(requests, rows, max_model_len)
    if starts is not None:
        ranges, split = _parts(requests), UNEVEN
    elif requests > MAX_REQUESTS:
        # Several launches that share out the work by the real lengths are much faster
        # than one with equal pieces of every request if the lengths differ.
        most = (4 if mixed else 2 if rows > 2 else 1) * MAX_REQUESTS
        part = requests // len(_parts(requests))
        if requests <= most and _best_split(part, rows, max_model_len) == BY_PAGES:
            ranges, split = _parts(requests), BY_PAGES
        elif mixed and requests > most:
            return None
    heads = q, q_scale, kv_cache, weights, context_lens, block_tables
    if requests > 65535 or not _fits(*heads, max_model_len, out, starts, rows):
        return None
    return Plan(requests, rows, split, ranges, starts)


def mxfp4_paged_mqa_logits(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    out: torch.Tensor | None = None,
    starts: torch.Tensor | None = None,
    rows_per_request: int = 0,
    *,
    plan: Plan | None = None,
) -> torch.Tensor:
    """The call and the bits of ``mxfp4_paged_mqa_logits`` in
    aiter.ops.triton.attention.mqa_logits_mxfp4, which still does the calls that do not
    fit here. Only a scale byte of 0xFF (NaN) in the cache scores differently.

    *starts*, *rows_per_request*: for q of [rows, 1, 32, 64] where neighbouring rows
    belong to one request. *starts* (i32) has the first row of each request and the
    number of rows at the end, *rows_per_request* is the most rows of a request. Its
    rows then share the loads of the keys. *plan*: what
    :func:`plan_mxfp4_paged_mqa_logits` gave for this call.
    """
    heads = q, q_scale, kv_cache, weights, context_lens, block_tables
    if out is None and q.dim() == 4:
        shape = q.shape[0] * q.shape[1], max_model_len
        out = torch.empty(shape, dtype=torch.float32, device=q.device)
    if plan is None:
        plan = plan_mxfp4_paged_mqa_logits(
            *heads, max_model_len, out, starts, rows_per_request
        )
    if plan is None:
        return triton_op.mxfp4_paged_mqa_logits(*heads, max_model_len, out=out)
    batch, rows, split, ranges, starts = plan

    row_lengths = starts is not None or context_lens.numel() != batch
    kernel_rows = rows + rows % 2 if split == UNEVEN else rows
    launchers = _launchers(kernel_rows, split, q.device.index)
    # Bytes from one request to the next. All rows are passed with *starts*.
    addresses = [t.data_ptr() for t in (*heads, out)]
    steps = [0] * len(addresses)
    if starts is None:
        steps = [q.stride(0), rows * HEADS * 4, 0, rows * HEADS * 4]
        steps += [4 * rows if row_lengths else 4, 4 * block_tables.stride(0)]
        steps += [4 * rows * out.stride(0)]
    for first, last in ranges:
        requests = last - first
        x, y, inverse = _grid(split, requests, rows, max_model_len)
        # BY_REQUEST has one kernel for all numbers of requests.
        fits = [p for p in launchers if requests <= p * PASS_REQUESTS]
        at = [a + first * step for a, step in zip(addresses, steps, strict=True)]
        query, query_scale, keys, weight, lengths, tables, logits = at
        launch_preloaded(
            launchers[fits[0] if fits else max(launchers)],
            keys,
            tables,
            lengths,
            0 if starts is None else starts.data_ptr() + 4 * first,
            inverse,
            block_tables.stride(0),
            block_tables.shape[1],
            kv_cache.shape[0],
            max_model_len,
            requests << 1 | row_lengths,
            query,
            query_scale,
            weight,
            logits,
            q.stride(0),
            kv_cache.stride(0),
            out.stride(0),
            x,
            y,
            current_stream_arg(q.device),
            owner="mxfp4_paged_mqa_logits",
        )
    return out
