# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch for the gfx1250 sparse MLA decode with decode context parallelism: choice
of the best 2,048 keys over all ranks and attention over those of this rank."""

from __future__ import annotations

import functools
import math

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from .comm_collectives_host_shared import launch_preloaded, preload_launcher
from .kernels.mla_gfx1250.sparse_mla_common import RECORD
from .kernels.mla_gfx1250.sparse_mla_decode import (
    BEST,
    NUM_HEADS,
    Q_DIM,
    V_DIM,
    make_sparse_mla_decode_kernel,
)
from .kernels.tensor_shim import current_stream_arg

RANKS = (4, 8)
# Two rounds on 256 compute units.
MAX_ROWS = 512
# Up to here three blocks of 32 heads for a row fit the 256 compute units at once.
_SPLIT_ROWS = 256 // 3
# Sums of a row above this are computed again with the true maximum as the base.
_SUM_LIMIT = 2.0**60


@functools.cache
def _launcher(ranks: int, packed: bool, heads: int, device: int):
    """One for each *device*: a compiled kernel is loaded on one."""
    return make_sparse_mla_decode_kernel(ranks, packed, heads)


def _heads_per_block(rows: int) -> int:
    return 32 if rows <= _SPLIT_ROWS else NUM_HEADS


def _sizes(q: torch.Tensor, scores: torch.Tensor) -> tuple[bool, int, int]:
    """Whether the queries are packed, the number of ranks and of rows."""
    if q.dim() == 3:
        return True, scores.shape[1] // BEST, q.shape[0]
    return False, scores.shape[0], q.shape[1]


def takes_sparse_mla_decode(
    q: torch.Tensor,
    kv: torch.Tensor,
    scores: torch.Tensor,
    own_ids: torch.Tensor,
    requests: torch.Tensor,
    pages: torch.Tensor,
    rank: int,
    page: int,
    page_pitch: int,
    scale: float,
) -> bool:
    """Whether :func:`sparse_mla_decode` does this call."""
    if not q.is_cuda or q.dim() not in (3, 4) or get_gfx_runtime() != "gfx1250":
        return False
    if scores.dim() != q.dim() - 1 or kv.dim() != 2 or pages.dim() != 2:
        return False
    packed, ranks, rows = _sizes(q, scores)
    if ranks not in RANKS or not 1 <= rows <= MAX_ROWS:
        return False
    if not all(isinstance(x, int) for x in (rank, page, page_pitch)):
        return False
    slots = kv.shape[0]
    if not 0 <= rank < ranks or not isinstance(scale, (int, float)):
        return False
    if not 2 <= page <= page_pitch < 1 << 31 or not page <= slots < 1 << 31:
        return False
    if (slots - page) % page_pitch != 0 or not 0 < scale <= 1:
        return False
    tables, blocks = pages.shape
    # The kernel has the place in a row of the table as 32 bits of bytes.
    if not (1 <= blocks < 1 << 30 and blocks <= pages.stride(0) < 1 << 31):
        return False
    if pages.stride(1) != 1 or not 1 <= tables < 1 << 31:
        return False
    if q.device.index != torch.cuda.current_device():
        return False
    if packed:
        shapes = (rows, NUM_HEADS, RECORD), (rows, ranks * BEST)
    else:
        shapes = (ranks, rows, NUM_HEADS // ranks, Q_DIM), (ranks, rows, BEST)
    # (tensor, shape, dtype, alignment of the address)
    expected = (
        (q, shapes[0], torch.uint8 if packed else torch.bfloat16, 16),
        (kv, (slots, RECORD), torch.uint8, 16),
        (scores, shapes[1], torch.float32, 4),
        (own_ids, (rows, BEST), torch.int32, 4),
        (requests, (rows,), torch.int32, 4),
        (pages, pages.shape, torch.int32, 4),
    )
    return all(
        x.shape == shape
        and x.dtype == dtype
        and x.device == q.device
        and not x.is_neg()
        and x.data_ptr() % align == 0
        and (x is pages or x.is_contiguous())
        for x, shape, dtype, align in expected
    )


def sparse_mla_decode(
    q: torch.Tensor,
    kv: torch.Tensor,
    scores: torch.Tensor,
    own_ids: torch.Tensor,
    requests: torch.Tensor,
    pages: torch.Tensor,
    rank: int,
    page: int,
    page_pitch: int,
    scale: float,
    *,
    drop: bool = False,
    sum_limit: float = _SUM_LIMIT,
    checked: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attention of every query over those keys of *rank* that are among the best 2,048
    of all ranks.

    *q*: bf16 [ranks, rows, 96 / ranks, 576] with *scores* fp32 [ranks, rows, 2048], or
    fp8_k3_mla_640 records [rows, 96, 640] with *scores* [rows, ranks x 2048]. *own_ids*:
    [rows, 2048], the tokens of the scores of *rank*, negative: none. *requests*: [rows],
    row of *pages* [requests, blocks], the place of a block of ``page`` tokens in *kv*
    [slots, 640] in units of ``page_pitch`` records. A token without a page reads the
    first record, or is left out with *drop*. *checked*: the caller has asked
    :func:`takes_sparse_mla_decode`.

    Returns the output, bf16 [rows, 96, 512], and its logsumexp in natural logs.
    """
    packed, ranks, rows = _sizes(q, scores)
    out = torch.empty(rows, NUM_HEADS, V_DIM, dtype=torch.bfloat16, device=q.device)
    lse = torch.empty(rows, NUM_HEADS, dtype=torch.float32, device=q.device)
    if rows == 0:
        return out, lse
    if not checked and not takes_sparse_mla_decode(
        q, kv, scores, own_ids, requests, pages, rank, page, page_pitch, scale
    ):
        raise ValueError("sparse_mla_decode cannot take this call")
    heads = _heads_per_block(rows)
    inverse = ((1 << 32) + page - 1) // page
    tensors = (q, kv, scores, own_ids, requests, pages, out, lse)
    launch_preloaded(
        _launcher(ranks, packed, heads, q.device.index),
        *[x.data_ptr() for x in tensors],
        rows,
        kv.shape[0],
        rank,
        *pages.shape,
        pages.stride(0),
        page,
        inverse,
        page_pitch,
        int(drop),
        scale * math.log2(math.e),
        sum_limit,
        rows * (NUM_HEADS // heads),
        current_stream_arg(q.device),
        owner="sparse_mla_decode",
    )
    return out, lse


def preload_sparse_mla_decode(ranks: int, *, packed: bool = False) -> None:
    """Compile and load the kernels for *ranks* ranks on the current device, so that a
    graph capture can launch them."""
    args = *[0] * 8, *[1] * 10, *[1.0] * 2, 1, current_stream_arg()
    for heads in (32, NUM_HEADS):
        launch = _launcher(ranks, packed, heads, torch.cuda.current_device())
        preload_launcher(launch, *args)
