# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3 decode index block scores over the NVFP4 index cache (gfx1250),
and the decode top-k over them.

:func:`index_score_decode_nvfp4` computes what ATOM's Triton
``_decode_index_score_transposed_kernel`` computes on the FP4 index cache, with
the same instructions (see ``kernels.index_score_decode_nvfp4_gfx1250``);
:func:`index_select_decode` what its ``_topk_index_packed_kernel`` selects in
decode mode, sparse-table emit included
(``kernels.index_select_decode_gfx1250``); :func:`index_topk_decode_nvfp4` is
both.
"""

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import (
    get_cu_num,
    get_gfx_runtime,
    get_lds_capacity_bytes,
)

from .index_nvfp4 import int32_meta_supported, launch, nvfp4_index_cache_supported
from .kernels.index_nvfp4_gfx1250 import WAVE, sm_scale_log2e
from .kernels.index_score_decode_nvfp4_gfx1250 import (
    MAX_BLOCKS,
    MAX_ROWS,
    compile_index_score_decode_nvfp4,
)
from .kernels.index_select_decode_gfx1250 import (
    compile_index_select_decode,
    lds_bytes,
    plane_columns,
)
from .kernels.tensor_shim import ptr_arg

# Scorer workgroups a compute unit the launch aims for. The kernel fits 6 a CU
# (VGPRs, and LDS: 53 KB of 320 KB); 4 left the most bandwidth in the
# context-parallel scorer's sweeps on MI455X (batch 16-32, 64K-256K contexts).
WORKGROUPS_PER_CU = 4
# The selector takes four waves a row. MI455X, bs 15 / 16, graph bound 2574
# blocks (600K: 4688), replay event time, us, one -> four waves:
# 50K 13.2 -> 12.9, 88K 14.9 -> 12.6, 150K 17.0 -> 14.2, 300K 21.3 -> 14.7,
# 600K 30.6 -> 18.9 (each holds ~9 us of replay launch).

_REFUSED = (
    "[FlyDSL decode indexer] unsupported device, dtype, layout or extent: see "
    "index_topk_decode_nvfp4_supported and the op's argument shapes"
)


def score_programs(batch: int, blocks: int) -> int:
    """The scorer's grid: ``WORKGROUPS_PER_CU`` a CU, and enough that a split
    never needs more than the window (``MAX_BLOCKS``) -- see the kernel
    builder."""
    return max(WORKGROUPS_PER_CU * get_cu_num(), batch * (-(-blocks // MAX_BLOCKS) + 1))


def index_topk_decode_score_plane(heads: int, rows: int, max_block: int, device):
    """An fp32 score plane [heads, rows, max_block] the selector can read: a
    view of rows padded to whole 128-block steps, 16 B aligned. FP32 whatever
    torch's default dtype is (a serving engine sets its model dtype, BF16)."""
    full = torch.empty(
        heads, rows, plane_columns(max_block), dtype=torch.float32, device=device
    )
    return full[..., :max_block]


def index_score_decode_nvfp4_supported(idx_q, payload, scale, max_query_len) -> bool:
    """Whether :func:`index_score_decode_nvfp4` serves this query and cache:
    the index ops' shared layout
    (:func:`~.index_nvfp4.nvfp4_index_cache_supported`) and at most 32 (index
    head, query row) pairs a request."""
    return (
        nvfp4_index_cache_supported(idx_q, payload, scale)
        and 1 <= idx_q.shape[1] * max_query_len <= MAX_ROWS
    )


def _fp32_plane(score) -> bool:
    return (
        score.dim() == 3
        and score.is_cuda
        and score.dtype == torch.float32
        and (score.shape[2] <= 1 or score.stride(2) == 1)
    )


def _padded_plane(score, topk: int) -> bool:
    """The selector's part of :func:`index_select_decode_supported`."""
    cols = plane_columns(score.shape[2])
    last = (score.shape[0] - 1) * score.stride(0) + (score.shape[1] - 1) * score.stride(
        1
    )
    storage = score.untyped_storage()
    return (
        get_gfx_runtime() == "gfx1250"
        and 1 <= topk <= WAVE
        and score.shape[2] < 0xFFFF
        and lds_bytes(topk, cols) <= get_lds_capacity_bytes("gfx1250") // 2
        and score.stride(1) % 4 == 0
        and score.stride(0) % 4 == 0
        and score.data_ptr() % 16 == 0
        and storage.nbytes()
        >= score.data_ptr() - storage.data_ptr() + 4 * (last + cols)
    )


def index_select_decode_supported(score, topk: int) -> bool:
    """Whether :func:`index_select_decode` serves a score plane ``[heads, rows,
    max_block]`` fp32 at this ``topk``: gfx1250, ``topk`` within a wave, block
    ids within the packed key's 16 bits, a row's LDS (8 B a column at top-16)
    within half a CU's -- two selector workgroups a CU, as D's ~500 rows on
    256 CUs need -- and the plane's rows 16 B aligned and readable in whole
    128-block steps (:func:`index_topk_decode_score_plane`)."""
    return _fp32_plane(score) and _padded_plane(score, topk)


def index_topk_decode_nvfp4_supported(
    idx_q, payload, scale, score, max_query_len: int, topk: int
) -> bool:
    """Whether :func:`index_topk_decode_nvfp4` serves this query, cache and
    score plane (from :func:`index_topk_decode_score_plane`) at ``topk``; the
    op also checks its batch tensors and raises ``ValueError`` on any of it."""
    return (
        index_score_decode_nvfp4_supported(idx_q, payload, scale, max_query_len)
        and score.device == idx_q.device
        and index_select_decode_supported(score, topk)
    )


def _inputs_supported(
    score, seq_lens, max_query_len, *, cache=None, block_table=None, select=None
) -> bool:
    """The one input check of the three ops, each term once. ``cache`` =
    (idx_q, payload, scale): the scorer's; ``select`` = (topk_idx, sparse_bt,
    sparse_ctx, pages_per_block): the selector's. Ranks before any extent."""
    dev = score.device
    if not (_fp32_plane(score) and int32_meta_supported(dev, (seq_lens, 1))):
        return False
    heads = score.shape[0]
    batch = seq_lens.shape[0]
    rows = batch * max_query_len
    emit = select is not None and select[1] is not None
    ok = score.shape[1] >= rows and max(score.stride()[:2]) < 2**31
    if block_table is None:
        ok = ok and cache is None and not emit
    else:
        ok = (
            ok
            and int32_meta_supported(dev, (block_table, 2))
            and block_table.shape[0] >= batch
            and batch * block_table.stride(0)
            + min(score.shape[2], block_table.shape[1])
            < 2**31
        )
    if cache is not None:
        idx_q, payload, scale = cache
        ok = (
            ok
            and index_score_decode_nvfp4_supported(idx_q, payload, scale, max_query_len)
            and idx_q.device == dev
            and idx_q.shape[1] == heads
            and idx_q.shape[0] >= rows
            and max(*idx_q.stride()[:2], payload.stride(0), scale.stride(0)) < 2**31
        )
    if select is not None:
        topk_idx, sparse_bt, sparse_ctx, pages_per_block = select
        ok = (
            ok
            and int32_meta_supported(dev, (topk_idx, 3))
            and _padded_plane(score, topk_idx.shape[2])
            and topk_idx.shape[0] == heads
            and topk_idx.shape[1] >= rows
            and max(topk_idx.stride()[:2]) < 2**31
        )
    if emit:
        ok = (
            ok
            and sparse_ctx is not None
            and int32_meta_supported(dev, (sparse_bt, 2))
            and sparse_bt.shape[0] >= rows * heads
            and sparse_bt.shape[1] == topk_idx.shape[2] * pages_per_block
            and sparse_bt.stride(0) < 2**31
            and sparse_ctx.dtype == torch.int32
            and sparse_ctx.device == dev
            and sparse_ctx.numel() >= rows * heads
            and sparse_ctx.is_contiguous()
        )
    return ok


def _no_rows(seq_lens) -> bool:
    """An empty batch: nothing to launch, whatever the other buffers are."""
    return seq_lens.dim() == 1 and seq_lens.shape[0] == 0


def _launch_score(
    idx_q, payload, scale, score, block_table, seq_lens, sm_scale, max_query_len, blocks
):
    batch = seq_lens.shape[0]
    launch(
        compile_index_score_decode_nvfp4(heads=idx_q.shape[1], query_len=max_query_len),
        idx_q.device,
        ptr_arg(idx_q, fx.BFloat16),
        ptr_arg(payload, fx.Uint8),
        ptr_arg(scale, fx.Uint8),
        ptr_arg(block_table, fx.Int32),
        ptr_arg(seq_lens, fx.Int32),
        ptr_arg(score, fx.Float32),
        idx_q.stride(0),
        idx_q.stride(1),
        payload.stride(0),
        scale.stride(0),
        block_table.stride(0),
        score.stride(0),
        score.stride(1),
        blocks,
        score_programs(batch, blocks),
        sm_scale_log2e(sm_scale),
        batch,
    )


def _launch_select(
    score,
    seq_lens,
    topk_idx,
    max_query_len,
    init_blocks,
    local_blocks,
    blocks,
    block_table,
    sparse_bt,
    sparse_ctx,
    pages_per_block,
    block_page_stride,
):
    emit = sparse_bt is not None
    launch(
        # Keyed on the plane's width, not on ``blocks``: one build a plane.
        compile_index_select_decode(
            heads=score.shape[0],
            query_len=max_query_len,
            topk=topk_idx.shape[2],
            columns=plane_columns(score.shape[2]),
            emit=emit,
            pages_per_block=pages_per_block if emit else 1,
            block_page_stride=block_page_stride if emit else 1,
        ),
        score.device,
        ptr_arg(score, fx.Float32),
        ptr_arg(seq_lens, fx.Int32),
        ptr_arg(block_table if emit else seq_lens, fx.Int32),
        ptr_arg(topk_idx, fx.Int32),
        ptr_arg(sparse_bt if emit else topk_idx, fx.Int32),
        ptr_arg(sparse_ctx if emit else topk_idx, fx.Int32),
        score.stride(0),
        score.stride(1),
        block_table.stride(0) if emit else 0,
        topk_idx.stride(0),
        topk_idx.stride(1),
        sparse_bt.stride(0) if emit else 0,
        blocks,
        init_blocks,
        local_blocks,
        seq_lens.shape[0] * max_query_len,
    )


def index_score_decode_nvfp4(
    idx_q: torch.Tensor,  # [>= batch * max_query_len, heads, 128] bf16
    payload: torch.Tensor,  # [pages, 128, 64] bytes (e2m1 pairs)
    scale: torch.Tensor,  # [pages, 128, 8] bytes (E4M3)
    score: torch.Tensor,  # [heads, >= batch * max_query_len, max_block] fp32
    block_table: torch.Tensor,  # [>= batch, blocks] int32
    seq_lens: torch.Tensor,  # [batch] int32
    sm_scale: float,
    max_query_len: int,
) -> None:
    """``score[h, b * max_query_len + t, blk]`` for the first
    ``ceil(seq_lens[b] / 128)`` blocks of every request (at most what ``score``
    and ``block_table`` hold): the max over the block's keys before
    ``seq_lens[b] - max_query_len + t + 1`` of the query row's dot with the
    key, times ``sm_scale * log2(e)`` (the kernel's docstring has the exact
    arithmetic). Later blocks are not written.

    Everything read here is fixed once the buffers exist (shapes, strides,
    devices): safe to capture in a graph. Raises ``ValueError`` on what
    :func:`index_score_decode_nvfp4_supported` declines and on batch tensors
    the kernel cannot address; what only the device can see (page ids inside
    the cache) is the caller's, as with the Triton scorer.
    """
    if _no_rows(seq_lens):
        return
    if not _inputs_supported(
        score,
        seq_lens,
        max_query_len,
        cache=(idx_q, payload, scale),
        block_table=block_table,
    ):
        raise ValueError(_REFUSED)
    blocks = min(score.shape[2], block_table.shape[1])
    if blocks:
        _launch_score(
            idx_q,
            payload,
            scale,
            score,
            block_table,
            seq_lens,
            sm_scale,
            max_query_len,
            blocks,
        )


def index_select_decode(
    score: torch.Tensor,  # [heads, >= batch * max_query_len, max_block] fp32
    seq_lens: torch.Tensor,  # [batch] int32
    topk_idx: torch.Tensor,  # [heads, >= batch * max_query_len, topk] int32
    max_query_len: int,
    init_blocks: int,
    local_blocks: int,
    *,
    block_table: torch.Tensor | None = None,  # [>= batch, blocks] int32
    sparse_bt: torch.Tensor | None = None,  # [>= rows * heads, topk * pages] int32
    sparse_ctx: torch.Tensor | None = None,  # [>= rows * heads] int32
    pages_per_block: int = 1,
    block_page_stride: int = 1,
) -> None:
    """ATOM's decode block selection (``_topk_index_packed_kernel`` with
    ``DECODE_MAX_Q = max_query_len``, ``NUM_KV_HEADS = heads``) over ``score``:
    for row ``r = b * max_query_len + t`` and head ``h``, the ``topk`` best of
    the row's ``(seq_lens[b] - max_query_len + t + 128) // 128`` blocks (at
    most what ``score`` and a given ``block_table`` hold) by ATOM's
    ``_pack_score_key`` (the first ``init_blocks`` pinned at 1e30, the last
    ``local_blocks`` at 1e29), in that order, into ``topk_idx[h, r]``, -1 past
    their number. With ``sparse_bt`` (and ``block_table``, ``sparse_ctx``)
    also the attention's table row ``r * heads + h`` and its context length
    (``_emit_sparse_block_table_row``; the row is zero-filled to its
    ``topk * pages_per_block`` columns). Only the first
    ``batch * max_query_len`` rows are written; graph-safe. Needs
    ``1 <= max_query_len < 128``; raises ``ValueError`` on that, on a plane
    :func:`index_select_decode_supported` declines and on batch tensors the
    kernel cannot address."""
    if _no_rows(seq_lens):
        return
    select = (topk_idx, sparse_bt, sparse_ctx, pages_per_block)
    if not 1 <= max_query_len < 128 or not _inputs_supported(
        score, seq_lens, max_query_len, block_table=block_table, select=select
    ):
        raise ValueError(_REFUSED)
    blocks = score.shape[2]
    if block_table is not None:
        blocks = min(blocks, block_table.shape[1])
    _launch_select(
        score,
        seq_lens,
        topk_idx,
        max_query_len,
        init_blocks,
        local_blocks,
        blocks,
        block_table,
        sparse_bt,
        sparse_ctx,
        pages_per_block,
        block_page_stride,
    )


def index_topk_decode_nvfp4(
    idx_q: torch.Tensor,
    payload: torch.Tensor,
    scale: torch.Tensor,
    score: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    max_query_len: int,
    topk_idx: torch.Tensor,
    init_blocks: int,
    local_blocks: int,
    *,
    sparse_bt: torch.Tensor | None = None,
    sparse_ctx: torch.Tensor | None = None,
    pages_per_block: int = 1,
    block_page_stride: int = 1,
) -> None:
    """The decode indexer: :func:`index_score_decode_nvfp4` into ``score`` (a
    plane from :func:`index_topk_decode_score_plane`, made for the call: its
    live blocks are overwritten), then :func:`index_select_decode`; arguments
    as there, checked once. Both launches see the same blocks: what ``score``
    and ``block_table`` both hold. Graph-safe."""
    if _no_rows(seq_lens):
        return
    select = (topk_idx, sparse_bt, sparse_ctx, pages_per_block)
    if not _inputs_supported(
        score,
        seq_lens,
        max_query_len,
        cache=(idx_q, payload, scale),
        block_table=block_table,
        select=select,
    ):
        raise ValueError(_REFUSED)
    blocks = min(score.shape[2], block_table.shape[1])
    if blocks:
        _launch_score(
            idx_q,
            payload,
            scale,
            score,
            block_table,
            seq_lens,
            sm_scale,
            max_query_len,
            blocks,
        )
    _launch_select(
        score,
        seq_lens,
        topk_idx,
        max_query_len,
        init_blocks,
        local_blocks,
        blocks,
        block_table,
        sparse_bt,
        sparse_ctx,
        pages_per_block,
        block_page_stride,
    )
