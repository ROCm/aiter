# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3 decode indexer over the NVFP4 index cache (gfx1250).

:func:`index_topk_decode_nvfp4` is two launches: the block scores of ATOM's
Triton ``_decode_index_score_tiled_kernel``, here on the FP4 index cache
(``kernels.index_score_decode_nvfp4_gfx1250``),
then what its ``_topk_index_packed_kernel`` selects in decode mode, sparse-table
emit included (``kernels.index_select_decode_gfx1250``).
"""

import os

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import (
    get_cu_num,
    get_lds_capacity_bytes,
    get_num_xcds,
)

from .index_nvfp4 import int32_meta_supported, launch, nvfp4_index_cache_supported
from .kernels.index_nvfp4_gfx1250 import WAVE, sm_scale_log2e
from .kernels.index_score_decode_nvfp4_gfx1250 import (
    MAX_BLOCKS,
    MAX_ROWS,
    PLAN_WORDS,
    compile_index_score_decode_nvfp4,
)
from .kernels.index_select_decode_gfx1250 import (
    compile_index_select_decode,
    lds_bytes,
    plane_columns,
)
from .kernels.tensor_shim import ptr_arg

# Scorer workgroups a compute unit the launch aims for. The kernel fits 6 a CU
# (VGPRs, and LDS: 53 KB of 320 KB); 4 left the most bandwidth in
# sweeps on MI455X (batch 16-32, 64K-256K contexts).
WORKGROUPS_PER_CU = 4
# The selector takes four waves a row. MI455X, bs 15 / 16, graph bound 2574
# blocks (600K: 4688), replay event time, us, one -> four waves:
# 50K 13.2 -> 12.9, 88K 14.9 -> 12.6, 150K 17.0 -> 14.2, 300K 21.3 -> 14.7,
# 600K 30.6 -> 18.9 (each holds ~9 us of replay launch).

# The M3.1 D builds of both kernels (``AITER_M3_DECODE_INDEXER_TUNED=0``, read
# at import, restores the 12-08 ones). MI455X, DEP4 rank shapes (N requests x 8
# rows x 4 index heads, a 4096-column plane), hipgraph replay of 16 layers,
# us a launch (12-08 -> these), N = 1 / 2 / 3 / 5 / 12:
# - scorer, 160K: 4.8 / 6.4 / 7.5 / 8.5 / 15.3 -> 4.1 / 5.1 / 5.9 / 7.2 / 14.0;
#   300K: 6.5 / 7.8 / 9.2 / 12.8 / 27.1 -> 5.1 / 6.4 / 8.0 / 11.1 / 27.2. Each
#   XCD scores a run of consecutive splits (a score row's neighbouring blocks
#   are written from one L2, not from eight: the end-of-kernel write-back of
#   partial lines was ~1.5 us), and the split's [row][block] values are stored
#   in ceil(32 S / 128) passes instead of the window's 32.
# - selector, 160K: 5.0 -> 4.3, 300K: 6.1 -> 5.2: the wave cut from ranks (32
#   independent compares, not a 49-step bit search), survivors by one LDS atomic
#   a lane and step (not a wave-serial ballot chain).
# Bit for bit the same scores, ids, tables and context lengths.
_TUNED = os.environ.get("AITER_M3_DECODE_INDEXER_TUNED", "1") != "0"
_SCORE_TAIL = _TUNED
_SELECT_TUNED = {"cut_rank": True, "compact": True} if _TUNED else {}
# AITER_M3_SCORE_PLAN_WG_PER_CU=k (read at import, default 0: off): the scorer
# cuts its splits for k workgroups a CU -- one dispatch round -- whenever the
# split stays within the window; the grid stays score_programs(), sized for the
# worst-case lengths, and its workgroups past the last split exit. At 26
# requests x 145K (8192-block plane) the 1,696-workgroup grid gives 1,638 splits
# of 18 blocks: 102 more than the 1,536 the CUs hold (6 a CU, LDS-bound), run
# as a second round. The same blocks a split, the same math a block: the same
# scores. The plan-reading layers (``score_plan_write=False``) read the records
# and are unchanged.


def _plan_wg_per_cu(value: str) -> int:
    """The switch's k: 0 (off) or 4, 5, 6, the measured values. Below
    WORKGROUPS_PER_CU it would cut fewer splits than the default grid."""
    if value not in ("0", "4", "5", "6"):
        raise ValueError(
            f"AITER_M3_SCORE_PLAN_WG_PER_CU={value!r}: use 0 (off), 4, 5 or 6"
        )
    return int(value)


_PLAN_WG_PER_CU = _plan_wg_per_cu(os.environ.get("AITER_M3_SCORE_PLAN_WG_PER_CU", "0"))


def _score_xcds() -> int:
    """XCDs the scorer places consecutive splits on (1: no placement)."""
    if not _TUNED:
        return 1
    x = get_num_xcds(default=1)
    return x if x > 1 else 1


_REFUSED = (
    "[FlyDSL decode indexer] unsupported device, dtype, layout or extent: see "
    "index_topk_decode_nvfp4_supported and the op's argument shapes"
)


def score_programs(batch: int, blocks: int) -> int:
    """The scorer's grid: ``WORKGROUPS_PER_CU`` a CU, and enough that a split
    never needs more than the window (``MAX_BLOCKS``) -- see the kernel
    builder; a whole number of XCD rounds when the kernel places splits by XCD
    (each XCD then owns grid / XCDs workgroups, which hold its run)."""
    g = max(WORKGROUPS_PER_CU * get_cu_num(), batch * (-(-blocks // MAX_BLOCKS) + 1))
    x = _score_xcds()
    return -(-g // x) * x


def index_topk_decode_score_plan(batch: int, blocks: int, device):
    """The records of a shared decode-scorer plan (ATOM's
    ``ATOM_M3_DECODE_INDEX_SHARED_PLAN``): one row of PLAN_WORDS int32 a scorer
    workgroup of a launch over ``batch`` requests and ``blocks`` blocks. The
    step's first scorer launch writes them (``score_plan_write=True``), the
    later layers read them; same lengths and block table in between."""
    return torch.zeros(
        (score_programs(batch, blocks), PLAN_WORDS), dtype=torch.int32, device=device
    )


def index_topk_decode_score_plane(heads: int, rows: int, max_block: int, device):
    """An fp32 score plane [heads, rows, max_block] the selector can read: a
    view of rows padded to whole 128-block steps, 16 B aligned. FP32 whatever
    torch's default dtype is (a serving engine sets its model dtype, BF16)."""
    full = torch.empty(
        heads, rows, plane_columns(max_block), dtype=torch.float32, device=device
    )
    return full[..., :max_block]


def _plane_supported(score, topk: int) -> bool:
    """An fp32 plane ``[heads, rows, max_block]`` the selector serves at
    ``topk``: ``topk`` within a wave, a row's LDS (8 B a column at top-16)
    within half a CU's -- two selector workgroups a CU, as D's ~500 rows on 256
    CUs need; it also keeps block ids within the packed key's 16 bits -- and the rows
    16 B aligned and readable in whole 128-block steps."""
    if not (
        score.dim() == 3
        and score.dtype == torch.float32
        and (score.shape[2] <= 1 or score.stride(2) == 1)
    ):
        return False
    cols = plane_columns(score.shape[2])
    last = (score.shape[0] - 1) * score.stride(0) + (score.shape[1] - 1) * score.stride(
        1
    )
    storage = score.untyped_storage()
    return (
        1 <= topk <= WAVE
        and lds_bytes(topk, cols) <= get_lds_capacity_bytes("gfx1250") // 2
        and score.stride(1) % 4 == 0
        and score.stride(0) % 4 == 0
        and score.data_ptr() % 16 == 0
        and storage.nbytes()
        >= score.data_ptr() - storage.data_ptr() + 4 * (last + cols)
    )


def index_topk_decode_nvfp4_supported(
    idx_q, payload, scale, score, max_query_len: int, topk: int
) -> bool:
    """Whether :func:`index_topk_decode_nvfp4` serves this query, cache and
    score plane (from :func:`index_topk_decode_score_plane`) at ``topk``: the
    index ops' shared layout (:func:`~.index_nvfp4.nvfp4_index_cache_supported`),
    at most 32 (index head, query row) pairs a request, and the plane on the
    query's GPU. The op also checks its batch tensors and raises ``ValueError``
    on any of it."""
    return (
        nvfp4_index_cache_supported(idx_q, payload, scale)
        and 1 <= idx_q.shape[1] * max_query_len <= MAX_ROWS
        and score.device == idx_q.device
        and _plane_supported(score, topk)
    )


def _inputs_supported(
    idx_q,
    payload,
    scale,
    score,
    block_table,
    seq_lens,
    max_query_len,
    topk_idx,
    sparse_bt,
    sparse_ctx,
    pages_per_block,
) -> bool:
    """The op's input check, each term once, ranks before any extent."""
    dev = score.device
    if not (
        int32_meta_supported(dev, (seq_lens, 1), (block_table, 2), (topk_idx, 3))
        and index_topk_decode_nvfp4_supported(
            idx_q, payload, scale, score, max_query_len, topk_idx.shape[2]
        )
    ):
        return False
    heads = score.shape[0]
    batch = seq_lens.shape[0]
    rows = batch * max_query_len
    ok = (
        idx_q.shape[1] == heads
        and min(idx_q.shape[0], score.shape[1], topk_idx.shape[1]) >= rows
        and topk_idx.shape[0] == heads
        and block_table.shape[0] >= batch
        and batch * block_table.stride(0) + min(score.shape[2], block_table.shape[1])
        < 2**31
        and max(
            *score.stride()[:2],
            *idx_q.stride()[:2],
            *topk_idx.stride()[:2],
            payload.stride(0),
            scale.stride(0),
        )
        < 2**31
    )
    if sparse_bt is None or sparse_ctx is None:  # the emit takes both or neither
        return ok and sparse_bt is sparse_ctx
    return (
        ok
        and int32_meta_supported(dev, (sparse_bt, 2))
        and sparse_bt.shape[0] >= rows * heads
        and sparse_bt.shape[1] == topk_idx.shape[2] * pages_per_block
        and sparse_bt.stride(0) < 2**31
        and sparse_ctx.dtype == torch.int32
        and sparse_ctx.device == dev
        and sparse_ctx.numel() >= rows * heads
        and sparse_ctx.is_contiguous()
    )


def _launch_score(
    idx_q,
    payload,
    scale,
    score,
    block_table,
    seq_lens,
    sm_scale,
    max_query_len,
    blocks,
    plan=None,
    plan_write=False,
):
    batch = seq_lens.shape[0]
    if plan is not None and not (
        plan.dtype == torch.int32
        and plan.is_contiguous()
        and plan.dim() == 2
        and plan.shape[1] == PLAN_WORDS
        and plan.shape[0] >= score_programs(batch, blocks)
        and plan.device == idx_q.device
    ):
        raise ValueError(
            "score_plan: [score_programs(batch, blocks), PLAN_WORDS] int32 on the query's GPU"
        )
    x = _score_xcds()
    plan_mode = 0 if plan is None else (1 if plan_write else 2)
    launch(
        compile_index_score_decode_nvfp4(
            heads=idx_q.shape[1],
            query_len=max_query_len,
            xcds=x if x > 1 else 0,
            tail=_SCORE_TAIL,
            plan_mode=plan_mode,
            plan_groups=_PLAN_WG_PER_CU * get_cu_num() if plan_mode != 2 else 0,
        ),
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
        ptr_arg(plan if plan is not None else seq_lens, fx.Int32),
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
            **_SELECT_TUNED,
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
    score_plan: torch.Tensor | None = None,
    score_plan_write: bool = False,
) -> None:
    """The decode indexer. First ``score[h, b * max_query_len + t, blk]`` for
    the first ``ceil(seq_lens[b] / 128)`` blocks of every request: the max over
    the block's keys before ``seq_lens[b] - max_query_len + t + 1`` of the query
    row's dot with the key, times ``sm_scale * log2(e)`` (the scorer kernel's
    docstring has the exact arithmetic); ``score`` is a plane from
    :func:`index_topk_decode_score_plane`, made for the call. Then ATOM's
    decode block selection (``_topk_index_packed_kernel``, ``DECODE_MAX_Q =
    max_query_len``, ``NUM_KV_HEADS = heads``): for row ``r = b * max_query_len
    + t`` and head ``h``, the ``topk`` best of the row's ``(seq_lens[b] -
    max_query_len + t + 128) // 128`` blocks by ``_pack_score_key`` (the first
    ``init_blocks`` pinned at 1e30, the last ``local_blocks`` at 1e29), in that
    order, into ``topk_idx[h, r]``, -1 past their number. With ``sparse_bt``
    and ``sparse_ctx`` (both or neither) also the attention's table row ``r * heads + h`` and
    its context length (``_emit_sparse_block_table_row``; the row is
    zero-filled to its ``topk * pages_per_block`` columns).

    Both launches see the same blocks: what ``score`` and a ``block_table`` row
    both hold. Only the first ``batch * max_query_len`` rows are written, an
    empty batch launches nothing. Everything read here is fixed once the
    buffers exist (shapes, strides, devices): safe to capture in a graph.
    Raises ``ValueError`` on what :func:`index_topk_decode_nvfp4_supported`
    declines and on batch tensors the kernels cannot address; what only the
    device can see (page ids inside the cache) is the caller's, as with the
    Triton kernels."""
    if seq_lens.dim() == 1 and seq_lens.shape[0] == 0:
        return
    if not _inputs_supported(
        idx_q,
        payload,
        scale,
        score,
        block_table,
        seq_lens,
        max_query_len,
        topk_idx,
        sparse_bt,
        sparse_ctx,
        pages_per_block,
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
            score_plan,
            score_plan_write,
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
