# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host wrapper for FlyDSL gfx950 paged MXFP4 MQA logits (DeepSeek-V4.1-Flash)."""

from __future__ import annotations

import torch

from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime

from .kernels.mqa_logits.pa_mqa_logits_mxfp4_gfx950 import (
    BLOCK_KV,
    HEAD_BYTES,
    NUM_HEADS,
    NUM_SCALES,
    WAVES_PER_EU,
    compile_pa_mqa_logits_mxfp4_gfx950,
)
from .kernels.tensor_shim import _run_compiled, current_stream_arg

__all__ = [
    "flydsl_pa_mqa_logits_mxfp4",
    "flydsl_pa_mqa_logits_mxfp4_supported",
]

_COMPUTE_CHUNK = 512
_CAP_ENGAGE = 4
_MIN_TILES_PER_SPLIT = 4
_MAX_TILES_PER_SPLIT = 40
_SPLIT_OVERHEAD_TILES = 2
_TWO_PHASE_RATIO = 6
_MAX_KV_BYTES = 1 << 32


def _tensor_spec(t: torch.Tensor) -> tuple:
    """Cache-key fragment capturing dtype, rank, and which axes are unit-stride."""
    return (t.dtype, t.ndim, tuple(s == 1 for s in t.stride()))


def _plan_block_m(num_heads: int, next_n: int) -> int:
    if next_n >= _COMPUTE_CHUNK:
        return 3 if num_heads <= 32 else 1
    if next_n > 8:
        return 3 if next_n < 64 else 4
    return 1


def _kv_splits(
    row_blocks: int, max_model_len: int, target_wgs: int, flat_work: bool = False
) -> int:
    n_tiles = max(1, (max_model_len + BLOCK_KV - 1) // BLOCK_KV)
    by_occupancy = (target_wgs + row_blocks - 1) // row_blocks
    by_balance = (n_tiles + _MAX_TILES_PER_SPLIT - 1) // _MAX_TILES_PER_SPLIT
    by_length = max(1, n_tiles // _MIN_TILES_PER_SPLIT)
    if (
        by_occupancy < by_balance < _CAP_ENGAGE * by_occupancy
        and row_blocks * by_balance < 2 * target_wgs
    ):
        whole = max(1, target_wgs // row_blocks)
        if whole * row_blocks >= 0.9 * target_wgs:
            by_balance = by_occupancy = whole
    splits = max(1, min(max(by_occupancy, by_balance), by_length))
    if flat_work and row_blocks * splits > target_wgs:

        def makespan(s: int) -> int:
            rounds = (row_blocks * s + target_wgs - 1) // target_wgs
            return rounds * ((n_tiles + s - 1) // s + _SPLIT_OVERHEAD_TILES)

        candidates = range(max(1, splits // 2), min(2 * splits, by_length) + 1)
        splits = min(candidates, key=lambda s: (makespan(s), -s))
    return splits


def _two_phase(units: int, splits: int, target_wgs: int) -> tuple[int, int, int]:
    if units * splits <= 2 * target_wgs:
        return splits, 0, 64
    s2 = max(1, (target_wgs + units // 2) // units)
    s1 = splits - s2 if splits > 2 * s2 else splits
    share = (64 * _TWO_PHASE_RATIO * s1) // (_TWO_PHASE_RATIO * s1 + s2)
    if share >= 64:
        return splits, 0, 64
    return s1, s2, share


def _page_size(kv_cache: torch.Tensor) -> int:
    if kv_cache.ndim < 2 or kv_cache.shape[0] == 0 or not kv_cache.is_contiguous():
        return 0
    row_bytes = HEAD_BYTES + NUM_SCALES
    page_bytes = kv_cache.numel() // kv_cache.shape[0]
    if page_bytes % row_bytes != 0:
        return 0
    return page_bytes // row_bytes


def flydsl_pa_mqa_logits_mxfp4_supported(
    q: torch.Tensor,
    q_scales: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_model_len: int,
    kv_scale_cache: torch.Tensor | None = None,
    out_logits: torch.Tensor | None = None,
    clean_logits: bool = True,
    preshuffle: int = 1,
    scale_mode: int = 1,
    dynamic: int = 0,
    schedule: torch.Tensor | None = None,
    row_ends: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    next_n: int | None = None,
    use_gather: bool = False,
    candidates: torch.Tensor | dict | None = None,
    block_scores: torch.Tensor | None = None,
    calc_logits: bool = True,
    calc_block_scores: bool = False,
) -> bool:
    """Return whether the gfx950 FlyDSL MXFP4 MQA logits kernel handles this call."""
    if get_gfx_runtime() != "gfx950":
        return False
    if max_model_len < 0 or (next_n is not None and next_n <= 0):
        return False
    if (
        query_start_loc is None
        or row_ends is None
        or kv_scale_cache is not None
        or not preshuffle
        or scale_mode != 1
        or dynamic
        or schedule is not None
        or use_gather
        or candidates is not None
        or block_scores is not None
        or not calc_logits
        or calc_block_scores
    ):
        return False
    # Kernel only writes columns < row_ends[r]; caller-supplied out_logits with
    # clean_logits=True requires writing -inf to tail columns (handled by Gluon).
    if clean_logits and out_logits is not None:
        return False
    if not q.is_cuda or q.ndim != 3 or q.dtype != torch.uint8:
        return False
    total_rows, num_heads, head_bytes = q.shape
    if (num_heads, head_bytes) != (NUM_HEADS, HEAD_BYTES) or not q.is_contiguous():
        return False
    if (
        q_scales.device != q.device
        or q_scales.dtype != torch.uint8
        or q_scales.shape != (total_rows, NUM_HEADS, NUM_SCALES)
        or not q_scales.is_contiguous()
    ):
        return False
    if (
        kv_cache.device != q.device
        or kv_cache.dtype != torch.uint8
        or kv_cache.shape[0] <= 0
        or kv_cache.numel() >= _MAX_KV_BYTES
    ):
        return False
    page_size = _page_size(kv_cache)
    if page_size == 0 or page_size % BLOCK_KV != 0:
        return False
    if (
        weights.device != q.device
        or weights.dtype != torch.float32
        or weights.shape != (total_rows, NUM_HEADS)
        or not weights.is_contiguous()
    ):
        return False
    if (
        query_start_loc.device != q.device
        or query_start_loc.dtype != torch.int32
        or query_start_loc.ndim != 1
        or query_start_loc.shape[0] < 2
        or query_start_loc.stride(0) != 1
    ):
        return False
    batch = query_start_loc.shape[0] - 1
    if (
        context_lens.device != q.device
        or context_lens.dtype != torch.int32
        or context_lens.shape != (batch,)
        or context_lens.stride(0) != 1
    ):
        return False
    if (
        row_ends.device != q.device
        or row_ends.dtype != torch.int32
        or row_ends.shape != (total_rows,)
        or row_ends.stride(0) != 1
    ):
        return False
    if (
        block_table.device != q.device
        or block_table.dtype != torch.int32
        or block_table.ndim != 2
        or block_table.shape[0] != batch
        or block_table.shape[1] == 0
        or block_table.stride(1) != 1
    ):
        return False
    return not (
        out_logits is not None
        and (
            out_logits.device != q.device
            or out_logits.dtype != torch.float32
            or out_logits.shape != (total_rows, max_model_len)
            or out_logits.stride(1) != 1
        )
    )


def flydsl_pa_mqa_logits_mxfp4(
    q: torch.Tensor,
    q_scales: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    max_model_len: int,
    kv_scale_cache: torch.Tensor | None = None,
    out_logits: torch.Tensor | None = None,
    clean_logits: bool = True,
    preshuffle: int = 1,
    scale_mode: int = 1,
    dynamic: int = 0,
    schedule: torch.Tensor | None = None,
    row_ends: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    next_n: int | None = None,
    use_gather: bool = False,
    candidates: torch.Tensor | dict | None = None,
    block_scores: torch.Tensor | None = None,
    calc_logits: bool = True,
    calc_block_scores: bool = False,
    candidate_block_size: int = 8,
) -> torch.Tensor:
    """FlyDSL gfx950 paged MXFP4 MQA logits for packed prefill rows.

    Accepts MXFP4 ``q`` ``[rows, 32, 64]`` uint8, ``q_scales`` ``[rows, 32, 4]``
    uint8, preshuffled packed ``kv_cache`` ``[pages, page_size, 1, 68]`` uint8,
    and fp32 ``weights`` ``[rows, 32]``. Writes ``logits[r, t]`` for
    ``t < row_ends[r]``.
    """
    del candidate_block_size
    if not flydsl_pa_mqa_logits_mxfp4_supported(
        q,
        q_scales,
        kv_cache,
        weights,
        context_lens,
        block_table,
        max_model_len,
        kv_scale_cache=kv_scale_cache,
        out_logits=out_logits,
        clean_logits=clean_logits,
        preshuffle=preshuffle,
        scale_mode=scale_mode,
        dynamic=dynamic,
        schedule=schedule,
        row_ends=row_ends,
        query_start_loc=query_start_loc,
        next_n=next_n,
        use_gather=use_gather,
        candidates=candidates,
        block_scores=block_scores,
        calc_logits=calc_logits,
        calc_block_scores=calc_block_scores,
    ):
        raise ValueError(
            "flydsl_pa_mqa_logits_mxfp4 received unsupported arguments or arch"
        )

    total_rows, num_heads, _ = q.shape
    batch = int(query_start_loc.shape[0]) - 1
    if out_logits is None:
        fill = float("-inf") if clean_logits else 0.0
        out_logits = torch.full(
            (total_rows, max_model_len), fill, dtype=torch.float32, device=q.device
        )
    if total_rows == 0 or max_model_len == 0:
        return out_logits

    page_size = _page_size(kv_cache)
    eff_next_n = next_n or max(1, total_rows // max(batch, 1))
    block_m = min(_plan_block_m(num_heads, eff_next_n), eff_next_n)
    units = total_rows // block_m + batch
    flat_work = 4 * total_rows <= max_model_len
    target_wgs = 4 * int(get_cu_num()) * WAVES_PER_EU
    num_kv_splits = _kv_splits(units, max_model_len, target_wgs, flat_work)
    s1, s2, share = _two_phase(units, num_kv_splits, target_wgs)
    num_kv_splits = s1 + s2
    plan = share | (s1 << 8)

    launcher = compile_pa_mqa_logits_mxfp4_gfx950(block_m, page_size, WAVES_PER_EU)
    spec_key = (
        q.device,
        _tensor_spec(q),
        _tensor_spec(q_scales),
        _tensor_spec(kv_cache),
        _tensor_spec(weights),
        _tensor_spec(context_lens),
        _tensor_spec(row_ends),
        _tensor_spec(query_start_loc),
        _tensor_spec(block_table),
        _tensor_spec(out_logits),
    )
    _run_compiled(
        launcher,
        q,
        q_scales,
        kv_cache,
        weights,
        context_lens,
        row_ends,
        query_start_loc,
        block_table,
        out_logits,
        int(batch),
        int(num_kv_splits),
        int(out_logits.stride(0)),
        int(block_table.stride(0)),
        int(block_table.shape[1]),
        int(units),
        int(plan),
        current_stream_arg(),
        specialization_key=spec_key,
    )
    return out_logits
