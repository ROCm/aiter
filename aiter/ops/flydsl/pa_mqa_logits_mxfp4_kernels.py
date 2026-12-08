# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL MXFP4 paged MQA logits on gfx950's MFMA-permuted KV plane.

The FlyDSL path of ``aiter.ops.opus.pa_mqa_logits_mxfp4.mqa_logits_mxfp4``
(``AITER_FLYDSL_MQA_LOGITS_MXFP4=1``): the same operands, in the layouts the
gfx950 KV writers lay out and the OPUS kernels read, scored by
``pa_mqa_logits_fp4_rowgroup`` with ``kv_layout="mfma"`` (no repacking)::

    q          [rows, H, 64] u8 (fp4x2)       q_scale  [rows, 2, 32, H / 16] u8
    kv_cache   [groups, 4, 64, 16] u8         kv_scale [groups, 2, 32, 4] u8
    weights    [rows, H] bf16                 out      [rows, >= width] f32, or
                                                       flat with out_offsets

A table entry names ``page_size * pages_per_block`` plane rows (``entry
rows``), its value the first page's id / ``pages_per_block``. Whole 64-row
groups (V4.1 full layers: 64 / 128 rows) are walked a group a step; entries
of 8-row multiples under that (V4.1 candidate layers: one 8-row page) a step
of eight pages.

The launch (rows a wave, waves a workgroup, the grid) is a function of the
config's static bounds only, so a captured graph keeps it; the kernel shares
the work out by the rows' real windows. Only ``out[r, c]`` for ``c <
row_ends[r]`` is written.
"""

from __future__ import annotations

import torch

from .kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup import (
    MFMA_GROUP_ROWS,
    flydsl_pa_mqa_logits_fp4_rowgroup,
    make_fp4_mqa_plan,
)

# what the kernel's MFMA layout covers: V4.1's 32 index heads, D = 128
_HEADS = (32,)
_PAGE_ROWS = 8  # the smallest page a step gathers (an aligned 8 rows of a group)


def _fd_pages(page_size: int, pages_per_block: int) -> tuple[int, int] | None:
    """(page size, pages a table entry) as the kernel walks them, or None:
    whole groups at 64, else 8-row pages."""
    entry_rows = page_size * pages_per_block
    if MFMA_GROUP_ROWS % page_size:
        return None
    if entry_rows % MFMA_GROUP_ROWS == 0:
        return MFMA_GROUP_ROWS, entry_rows // MFMA_GROUP_ROWS
    if entry_rows % _PAGE_ROWS == 0:
        return _PAGE_ROWS, entry_rows // _PAGE_ROWS
    return None


# One-row walks over a row's own table (V4.1 candidate rows): the steps a
# workgroup walks by the launch's row-steps (rows x 64-key steps at the
# width), OPUS's split for these rows; a row's parts a multiple of the XCDs, so
# part j of every row runs on one XCD, where the rows of a request -- most of
# their pages shared -- meet in its L2. MI355X, 2048 blocks a row, OPUS = 1:
# 96 rows 16.0 / 15.7 us, 384 rows 45.4 / 45.3 us (the default plan's 16-step
# walks: 47.7 us at 384 rows).
_CAND_WALK = ((3072, 2), (8192, 4), (24576, 8), (49152, 16))
_CAND_MAX_WALK = 32
_XCDS = 8
# One sequence of a few rows (V4.1 full layers, MTP decode of one request): a
# row a wave, the rows side by side, a workgroup a CU -- the default packs
# three rows a wave and waits on fewer, longer walks (1 x 6 rows at 32K keys:
# 6.3 us, default 7.3, OPUS 6.0; with four sequences the default is faster).
_FEW_ROWS = 8
_FEW_ROWS_WORKGROUPS = 256
# Full-layer prefill (tiles of 8 rows): four-wave workgroups, not eight
# (16384 rows in 4096-row chunks at 32K keys: 1469 us, eight 1496, OPUS 1416).
_PREFILL_QLEN = 8
_PREFILL_WARPS = 4
_STEP_KEYS = 64


def _plan_overrides(fd_page, max_rows, max_seqs, max_qlen, max_seq_len) -> dict:
    """make_fp4_mqa_plan arguments for the MFMA layout's shapes that its
    defaults (tuned on the preshuffle layouts) serve worse."""
    steps = -(-max_seq_len // _STEP_KEYS)
    if fd_page == _PAGE_ROWS and max_qlen == 1:
        total = max_rows * steps
        walk = next((w for top, w in _CAND_WALK if total <= top), _CAND_MAX_WALK)
        parts = -(-steps // walk)
        parts = -(-parts // _XCDS) * _XCDS
        return {"workgroups": max_rows * parts}
    if fd_page == MFMA_GROUP_ROWS and max_qlen > _PREFILL_QLEN:
        return {"num_warps": _PREFILL_WARPS}
    if fd_page == MFMA_GROUP_ROWS and max_seqs == 1 and 1 < max_rows <= _FEW_ROWS:
        return {
            "rows_per_wave": 1,
            "num_warps": max_qlen,
            "workgroups": min(_FEW_ROWS_WORKGROUPS, max(1, steps // 2) * max_rows),
        }
    return {}


def flydsl_mqa_logits_mxfp4_supported(
    heads: int, page_size: int, pages_per_block: int
) -> bool:
    """Whether the FlyDSL kernel takes a config of these heads and pages."""
    return heads in _HEADS and _fd_pages(page_size, pages_per_block) is not None


def flydsl_mqa_logits_mxfp4(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_scale: torch.Tensor,
    weights: torch.Tensor,
    block_tables: torch.Tensor,
    query_start_loc: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    heads: int,
    page_size: int,
    pages_per_block: int,
    max_rows: int,
    max_seqs: int,
    max_qlen: int,
    max_seq_len: int,
    block_table_width: int,
    out: torch.Tensor,
    out_offsets: torch.Tensor | None = None,
    weight_scale: float = 1.0,
) -> torch.Tensor:
    """Paged MQA logits of ``q``'s rows into ``out`` (the module docstring) on
    the current stream of ``q``'s device; the operands as
    ``mqa_logits_mxfp4`` checked them, the bounds the config's
    (``mqa_logits_mxfp4_config``). ``block_tables`` is read up to
    ``block_table_width`` columns, the kernel's compile-time bound, so tables
    of any width (at least that) share one kernel. The grid holds a
    workgroup for each of the M tiles ``max_qlen`` allows: a sequence of more
    rows than ``max_qlen`` (outside the config's contract) may go unscored.
    """
    rows = row_ends.numel()
    if rows == 0:
        return out
    fd_page, fd_ppb = _fd_pages(page_size, pages_per_block)
    plan = make_fp4_mqa_plan(
        num_seqs=max_seqs,
        max_qlen=max_qlen,
        num_rows=max_rows,
        heads=heads,
        page_size=fd_page,
        max_seq_len=max_seq_len,
        pages_per_block=fd_ppb,
        **_plan_overrides(fd_page, max_rows, max_seqs, max_qlen, max_seq_len),
    )
    with torch.cuda.device(q.device):
        flydsl_pa_mqa_logits_fp4_rowgroup(
            plan,
            q.view(torch.uint8),
            q_scale,
            kv_cache.view(torch.uint8),
            kv_scale,
            block_tables,
            weights,
            query_start_loc,
            row_ends,
            weight_scale=weight_scale,
            # flat: the kernel addresses out by element from out_offsets
            out=out if out_offsets is None else out.view(-1),
            out_offsets=None if out_offsets is None else out_offsets.view(-1)[:rows],
            kv_layout="mfma",
            max_blocks_per_seq=block_table_width,
            stream=torch.cuda.current_stream(q.device),
        )
    return out


__all__ = ["flydsl_mqa_logits_mxfp4", "flydsl_mqa_logits_mxfp4_supported"]
