# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Causal prefill block scores of index queries over an NVFP4 key cache (gfx1250),
and the same scorer fused with the top-16 block selection.

See ``kernels.index_score_prefill_nvfp4_gfx1250``.
"""

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_cu_num

from .index_nvfp4 import int32_meta_supported, launch, nvfp4_index_cache_supported
from .kernels.index_nvfp4_gfx1250 import sm_scale_log2e
from .kernels.index_score_prefill_nvfp4_gfx1250 import (
    CHUNK_MAX,
    INT32_MIN,
    TOPK,
    compile_index_score_prefill_nvfp4,
)
from .kernels.tensor_shim import ptr_arg


def _inputs_supported(idx_q, payload, scale, meta, scale_log2e) -> bool:
    """What the scorer and the fused op both assume of the query, the cache and
    the batch metadata ``(block_table, cu_seqlens_q, seq_lens, prefix_lens)``;
    ``scale_log2e`` = ``sm_scale_log2e(sm_scale)``. Ranks before any extent."""
    block_table, cu_seqlens_q, seq_lens, prefix_lens = meta
    if not (
        nvfp4_index_cache_supported(idx_q, payload, scale)
        and int32_meta_supported(
            idx_q.device,
            (block_table, 2),
            (cu_seqlens_q, 1),
            (seq_lens, 1),
            (prefix_lens, 1),
        )
        and cu_seqlens_q.shape[0] >= 1
    ):
        return False
    batch = cu_seqlens_q.shape[0] - 1
    return (
        # Scale pages 16 B aligned, as the payload's (a stride 8 mod 16 is untested;
        # a base 8 B off scored right on MI455X).
        scale.stride(0) % 16 == 0
        and scale.data_ptr() % 16 == 0
        and min(block_table.shape[0], seq_lens.shape[0], prefix_lens.shape[0]) >= batch
        # The kernel's int32 strides and its block-table index.
        and max(*idx_q.stride()[:2], payload.stride(0), scale.stride(0)) < 2**31
        and batch * block_table.stride(0) + block_table.shape[1] < 2**31
        # The kernel takes the block max before the scale.
        and 0.0 < scale_log2e < float("inf")
    )


def _score_supported(score, idx_q) -> bool:
    return (
        score.dim() == 3
        and score.device == idx_q.device
        and score.dtype == torch.float32
        and score.shape[0] == idx_q.shape[1]
        and score.shape[1] >= idx_q.shape[0]
        and (score.shape[2] <= 1 or score.stride(2) == 1)
    )


def _nothing_to_score(idx_q, cu_seqlens_q, max_block, max_query_len) -> bool:
    return (
        idx_q.shape[0] == 0
        or cu_seqlens_q.shape[0] == 1
        or max_block == 0
        or max_query_len <= 0
    )


def _launch(
    launcher, idx_q, payload, scale, out, meta, scale_log2e, chunk_blocks, blocks, grid
):
    """Launch a build over ``out`` (the scores, or the fused op's keys) on a
    ``grid`` of (query tiles, chunks); the batch and heads span its middle.
    ``blocks`` bounds every request's blocks."""
    block_table, cu_seqlens_q, seq_lens, prefix_lens = meta
    launch(
        launcher,
        idx_q.device,
        ptr_arg(idx_q, fx.BFloat16),
        ptr_arg(payload, fx.Uint8),
        ptr_arg(scale, fx.Uint8),
        ptr_arg(out, fx.Float32 if out.is_floating_point() else fx.Int64),
        ptr_arg(block_table, fx.Int32),
        ptr_arg(cu_seqlens_q, fx.Int32),
        ptr_arg(seq_lens, fx.Int32),
        ptr_arg(prefix_lens, fx.Int32),
        idx_q.shape[1],
        scale_log2e,
        chunk_blocks,
        blocks,
        idx_q.stride(0),
        idx_q.stride(1),
        payload.stride(0),
        scale.stride(0),
        out.stride(0),
        out.stride(1),
        block_table.stride(0),
        grid[0],
        cu_seqlens_q.shape[0] - 1,
        grid[1],
    )


def index_score_prefill_nvfp4_supported(
    idx_q,
    payload,
    scale,
    score,
    block_table,
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    sm_scale,
) -> bool:
    """Whether ``index_score_prefill_nvfp4`` takes these, its first nine arguments.
    The kernel gets bare pointers and strides, so these are what it assumes of
    them; the op raises ``ValueError`` when this is False."""
    meta = (block_table, cu_seqlens_q, seq_lens, prefix_lens)
    return _inputs_supported(
        idx_q, payload, scale, meta, sm_scale_log2e(sm_scale)
    ) and _score_supported(score, idx_q)


def index_score_prefill_nvfp4(
    idx_q: torch.Tensor,  # [total_q, heads, 128] bf16
    payload: torch.Tensor,  # [pages, 128, 64] uint8: e2m1 pairs
    scale: torch.Tensor,  # [pages, 128, 8] uint8 / float8_e4m3fn: one per 16 values
    score: torch.Tensor,  # [heads, >= total_q, max_block] fp32
    block_table: torch.Tensor,  # [reqs, max_blocks] int32
    cu_seqlens_q: torch.Tensor,  # [reqs + 1] int32
    seq_lens: torch.Tensor,  # [reqs] int32
    prefix_lens: torch.Tensor,  # [reqs] int32
    sm_scale: float,
    max_query_len: int,
    chunk_blocks: int,
    *,
    block_q: int = 256,
    waves: int = 4,
    ring: int = 4,
    fold_max: bool = False,
    pad_lds: bool = False,
) -> None:
    """For query row ``r`` of request ``b`` (at position ``prefix_lens[b] + r -
    cu_seqlens_q[b]``), index head ``h`` and 128-key block ``blk`` of ``b``'s pages
    (page ``block_table[b, blk]``)::

        score[h, r, blk] = max over the block's keys k at or before r's position of
                           dot(e4m3(clamp(idx_q[r, h], +-448)), dequant(K[k]))
                           * (sm_scale * log2(e))

    ``-inf`` for a block past the row's own. Written for the blocks up to that of
    the last row of r's ``block_q``-row tile, at most those ``score`` and a
    ``block_table`` row both hold; later entries are left as they are.
    ``chunk_blocks`` (blocks a CTA scores, at least 1) is clamped to
    ``CHUNK_MAX``; the scores do not depend on it, nor on the tile, ``fold_max``
    or ``pad_lds`` (see ``compile_index_score_prefill_nvfp4``).

    What only the device can see is the caller's to guarantee: ``cu_seqlens_q``
    ends at ``total_q``, ``max_query_len`` covers every request, and the pages
    of ``block_table`` are inside the cache."""
    meta = (block_table, cu_seqlens_q, seq_lens, prefix_lens)
    scale_log2e = sm_scale_log2e(sm_scale)
    if (
        chunk_blocks < 1
        or not _inputs_supported(idx_q, payload, scale, meta, scale_log2e)
        or not _score_supported(score, idx_q)
    ):
        raise ValueError(
            "index_score_prefill_nvfp4: unsupported device, dtype, layout, scale or "
            "chunk_blocks"
        )
    max_block = min(score.shape[2], block_table.shape[1])
    if _nothing_to_score(idx_q, cu_seqlens_q, max_block, max_query_len):
        return
    chunk_blocks = min(chunk_blocks, CHUNK_MAX)
    launcher = compile_index_score_prefill_nvfp4(
        block_q=block_q,
        waves=waves,
        ring=ring,
        fold_max=bool(fold_max),
        pad_lds=bool(pad_lds),
    )
    grid = (-(-max_query_len // block_q), -(-max_block // chunk_blocks))
    _launch(
        launcher, idx_q, payload, scale, score, meta, scale_log2e, chunk_blocks,
        max_block, grid,
    )  # fmt: skip


# Blocks a workgroup of the fused scorer + top-16 owns: a row hands on ``TOPK``
# keys a chunk. A longer chunk loads its query tile and fills its page ring
# fewer times, tries fewer blocks (a list restarts with its chunk) and leaves
# the merge fewer keys; a shorter one gives a short prefill more workgroups.
# The default is the longest power of two in [TOPK_CHUNK_MIN, TOPK_CHUNK_MAX]
# that still gives each CU TOPK_WORKGROUPS_PER_CU workgroups, and never so
# short that a row hands the merge more than TOPK_MERGE_MAX keys. On MI455X the
# derived chunk is level with 512 / 1024 at 384K (within run noise).
TOPK_CHUNK_MIN, TOPK_CHUNK_MAX = 32, 1024
TOPK_WORKGROUPS_PER_CU = 16
TOPK_MERGE_MAX = 1024


def index_topk_prefill_chunk_blocks(
    idx_q, max_query_len, batch, max_block, *, block_q=256, **_launch
) -> int:
    """The default ``chunk_blocks`` of :func:`index_topk_prefill_nvfp4` for this
    grid (the other launch keywords are accepted and do not matter). A power of
    two, so a caller compiling per chunk sees few values."""
    tiles = batch * idx_q.shape[1] * -(-max_query_len // block_q)
    floor = TOPK_CHUNK_MIN
    while floor < TOPK_CHUNK_MAX and -(-max_block // floor) * TOPK > TOPK_MERGE_MAX:
        floor *= 2
    chunk = TOPK_CHUNK_MAX
    while (
        chunk > floor
        and tiles * -(-max_block // chunk) < TOPK_WORKGROUPS_PER_CU * get_cu_num()
    ):
        chunk //= 2
    return chunk


# Where the fused op is the faster indexer (MI455X, 4 index heads, the fused op
# against the scorer at block_q=128, waves=2, ring=2, fold_max, pad_lds + ATOM's
# Triton selector, us):
#     32.7K rows on 384K / 600K / 300K context  2897 / 4362 / 2537 vs 3370 / 5994 / 2889
#     32.7K rows on 150K                        1310 vs 1322
#     32.7K rows on 50K                          587 vs  408
#     2K rows on 384K, 8K rows on 600K           354 vs  269, 1364 vs 1426
# A short context or few rows leave the fused op's per-chunk selection passes
# (its lists restart a chunk) a large share; there the two launches win.
TOPK_PREFERRED_MIN_ROWS = 8192
TOPK_PREFERRED_MIN_BLOCKS = 1024


def index_topk_prefill_nvfp4_preferred(idx_q, max_block) -> bool:
    """Whether the fused op is the faster prefill indexer for this call (rows of
    ``idx_q``, ``max_block`` 128-token blocks); a performance choice, not a
    limit: :func:`index_topk_prefill_nvfp4_supported` says what it serves."""
    return (
        idx_q.shape[0] >= TOPK_PREFERRED_MIN_ROWS
        and max_block >= TOPK_PREFERRED_MIN_BLOCKS
    )


def _topk_inputs_supported(idx_q, payload, scale, meta, sm_scale, max_block) -> bool:
    """The scorer's inputs, and block ids that fit the key's 16 bits."""
    return 0 <= max_block <= 0xFFFF and _inputs_supported(
        idx_q, payload, scale, meta, sm_scale_log2e(sm_scale)
    )


def index_topk_prefill_nvfp4_supported(
    idx_q,
    payload,
    scale,
    block_table,
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    sm_scale,
    topk,
    max_block,
) -> bool:
    """Whether :func:`index_topk_prefill_nvfp4` serves this call: what the scorer
    assumes of its inputs, 16 blocks a row and block ids that fit the key's 16
    bits."""
    meta = (block_table, cu_seqlens_q, seq_lens, prefix_lens)
    return topk == TOPK and _topk_inputs_supported(
        idx_q, payload, scale, meta, sm_scale, max_block
    )


def index_topk_prefill_nvfp4(
    idx_q: torch.Tensor,  # [total_q, heads, 128] bf16
    payload: torch.Tensor,  # [pages, 128, 64] uint8: e2m1 pairs
    scale: torch.Tensor,  # [pages, 128, 8] uint8 / float8_e4m3fn: one per 16 values
    block_table: torch.Tensor,  # [reqs, max_blocks] int32
    cu_seqlens_q: torch.Tensor,  # [reqs + 1] int32
    seq_lens: torch.Tensor,  # [reqs] int32
    prefix_lens: torch.Tensor,  # [reqs] int32
    sm_scale: float,
    max_query_len: int,
    max_block: int,
    init_blocks: int,
    local_blocks: int,
    *,
    chunk_blocks: int | None = None,
    block_q: int = 256,
    waves: int = 4,
    ring: int = 3,
    fold_max: bool = True,
    pad_lds: bool = True,
    sel32: bool = True,
) -> torch.Tensor:
    """The prefill scorer and ATOM's top-16 block selection in one launch: the
    scores of :func:`index_score_prefill_nvfp4` never reach memory.

    Returns ``[heads, total_q, chunks * 16]`` int64 (not contiguous), chunks =
    ceil(max_block / chunk_blocks): at ``z * 16`` the 16 best blocks of row r
    among the blocks ``[z, z + 1) * chunk_blocks`` it may attend, as the keys of
    ATOM's ``_pack_score_key`` (score, then the larger block; a NaN last; the
    first ``init_blocks`` and the row's last ``local_blocks`` blocks pinned),
    in no order, 0 for no block. The 16 largest keys of row r's first
    ``ceil(blocks of r / chunk_blocks)`` chunks are its selection, in order:
    every one of its 16 best blocks is in its chunk's 16, though a chunk may
    hold fewer than its own 16 best (blocks another chunk's rule out). The
    output is not initialised: r's later chunks hold no key or are not written
    (nor are rows past a request's ``cu_seqlens_q``), so the caller masks those
    chunks before taking a row's 16 largest keys.

    ``chunk_blocks`` defaults to :func:`index_topk_prefill_chunk_blocks`; it,
    the tile, ``fold_max``, ``pad_lds`` and ``sel32`` change no selection (see
    ``compile_index_score_prefill_nvfp4``). The defaults are the fastest build
    measured on MI455X. Raises ``ValueError`` where
    :func:`index_topk_prefill_nvfp4_supported` is False."""
    meta = (block_table, cu_seqlens_q, seq_lens, prefix_lens)
    if not _topk_inputs_supported(idx_q, payload, scale, meta, sm_scale, max_block):
        raise ValueError(
            "index_topk_prefill_nvfp4: unsupported device, dtype, layout, scale or "
            "block count"
        )
    total_q, heads, _ = idx_q.shape
    batch = cu_seqlens_q.shape[0] - 1
    if chunk_blocks is None:
        chunk_blocks = index_topk_prefill_chunk_blocks(
            idx_q, max_query_len, batch, max_block, block_q=block_q
        )
    if chunk_blocks < 1:
        raise ValueError(f"chunk_blocks must be positive, got {chunk_blocks}")
    chunks = (max_block + chunk_blocks - 1) // chunk_blocks
    # Column 0: the row's floor, shared by its workgroups.
    keys = torch.empty(
        (heads, total_q, 1 + chunks * TOPK), dtype=torch.int64, device=idx_q.device
    )
    if _nothing_to_score(idx_q, cu_seqlens_q, max_block, max_query_len):
        return keys[:, :, 1:]
    keys[:, :, 0] = INT32_MIN
    launcher = compile_index_score_prefill_nvfp4(
        block_q=block_q,
        waves=waves,
        ring=ring,
        select=(init_blocks, local_blocks),
        fold_max=bool(fold_max),
        pad_lds=bool(pad_lds),
        sel32=bool(sel32),
    )
    grid = (-(-max_query_len // block_q), chunks)
    _launch(
        launcher, idx_q, payload, scale, keys, meta, sm_scale_log2e(sm_scale),
        chunk_blocks, min(max_block, block_table.shape[1]), grid,
    )  # fmt: skip
    return keys[:, :, 1:]
