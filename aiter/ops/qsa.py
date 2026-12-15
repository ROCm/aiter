# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""QSA top-level dispatch.

``qsa_select_paged_tokens`` uses ``qsa_indexer_block_ids`` when
``allow_flydsl`` is set and the indexer shape is supported.
``qsa_sparse_paged_gqa`` uses ``flydsl_qsa_paged_gqa`` when
``allow_flydsl`` is set and the sparse-GQA shape is supported. The default
stays on the existing path, as does every other shape.

Consumers should import from here rather than from the backend-specific
modules directly.
"""

from collections.abc import Sequence

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.topk import top_k_per_row_prefill
from aiter.ops.triton.attention.qsa import (
    FP4_GROUP,
    FP8_DTYPE,
    FP8_MAX,
    qsa_cache_row_layout,
    qsa_expand_block_indices,
    qsa_store_quantized_rows,
)
from aiter.ops.triton.attention.qsa import (
    qsa_paged_mqa_logits as _triton_qsa_paged_mqa_logits,
)
from aiter.ops.triton.attention.qsa import (
    qsa_sparse_paged_gqa as _triton_qsa_sparse_paged_gqa,
)

try:
    from aiter.ops.flydsl.kernels.mqa_logits.qsa_flydsl_layout import (
        PAGE_SIZE as _FLYDSL_PAGE_SIZE,
    )
    from aiter.ops.flydsl.kernels.mqa_logits.qsa_flydsl_layout import (
        qsa_paged_mqa_logits_flydsl,
    )

    _HAS_FLYDSL = True
except ImportError:
    _HAS_FLYDSL = False

try:
    from aiter.ops.flydsl.qsa_sparse_prefill import (
        SELECTION_WIDTHS,
        flydsl_qsa_sparse_prefill,
        flydsl_qsa_sparse_prefill_available,
        flydsl_qsa_sparse_prefill_supports_selection,
    )

    _HAS_FLYDSL_PREFILL = True
except ImportError:
    _HAS_FLYDSL_PREFILL = False

try:
    from aiter.ops.flydsl import qsa_paged as _qsa_paged
except ImportError:
    _qsa_paged = None

_FLYDSL_QSA_ARCHS = ("gfx942", "gfx950")

DEFAULT_LOGITS_WORKSPACE_BYTES = 128 * 1024 * 1024


def _live_flydsl_qsa_arch() -> str | None:
    """gfx942 or gfx950 when that GPU is live, else None.

    No device raises ``RuntimeError`` from ``get_gfx_runtime``. An unknown
    arch raises ``KeyError``. Both stay on the existing path, as does any
    other architecture. The support gates return None when no device is
    visible, so the arch check is what keeps that case off FlyDSL.
    """
    try:
        arch = get_gfx_runtime()
    except (RuntimeError, KeyError):
        return None
    if arch in _FLYDSL_QSA_ARCHS:
        return arch
    return None


def _int32_token_index(tensor: torch.Tensor) -> torch.Tensor:
    """Contiguous int32 copy when ``tensor`` is int64. Other dtypes pass through.

    Sparse GQA and the indexer read int32. ``token_to_request`` on the public
    entry may be int64, and the Triton select path accepts int64 metadata.
    """
    if tensor.dtype == torch.int64:
        return tensor.to(torch.int32).contiguous()
    return tensor


def qsa_expand_selected_blocks(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    context_lens: torch.Tensor,
    token_to_request: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor | None = None,
    output_width: int | None = None,
) -> torch.Tensor:
    """``qsa_expand_block_indices``, on FlyDSL for a prefill-sized batch.

    A batch of more than 64 rows on gfx942 or gfx950, with int32 tensors,
    runs the FlyDSL expand, which is about twice as fast at 4096 rows. A
    smaller batch is launch-latency bound, where the Triton expand is as
    fast, so it and every other input stay on that kernel.
    """
    if (
        _qsa_paged is not None
        and block_indices.shape[0] > _qsa_paged._DECODE_MAX_ROWS
        and _live_flydsl_qsa_arch() is not None
        and _qsa_paged.qsa_expand_supported(
            block_indices, query_positions, context_lens, token_to_request, out
        )
        is None
    ):
        return _qsa_paged.flydsl_qsa_expand_block_indices(
            block_indices,
            query_positions,
            context_lens,
            token_to_request,
            compress_ratio,
            token_topk,
            out,
            output_width,
        )
    return qsa_expand_block_indices(
        block_indices,
        query_positions,
        context_lens,
        token_to_request,
        compress_ratio,
        token_topk,
        out,
        output_width,
    )


def qsa_paged_mqa_logits(
    q: torch.Tensor,
    compressed_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_request: torch.Tensor,
    query_positions: torch.Tensor,
    context_lens: torch.Tensor,
    compress_ratio: int = 4,
    score_divisor: float | None = None,
    max_columns: int | None = None,
    row_starts: torch.Tensor | None = None,
    allow_flydsl: bool = False,
    compressed_k_scale: torch.Tensor | None = None,
    stacked_decode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score compressed key groups.

    Dispatches to the FlyDSL MFMA scorer for large prefill batches when
    ``allow_flydsl`` is set and FlyDSL is available, otherwise falls through
    to the triton wrapper.

    FP8 / MXFP4 keys (with ``compressed_k_scale``) and ``stacked_decode`` are
    triton only.
    """
    if (
        allow_flydsl
        and _HAS_FLYDSL
        and compressed_k_scale is None
        and q.shape[0] > 256
        and q.stride(2) == 1
        and compressed_k_cache.stride(3) == 1
        and page_table.stride(1) == 1
        and q.shape[2] >= 16
        and compressed_k_cache.shape[1] == _FLYDSL_PAGE_SIZE
    ):
        divisor = q.shape[2] ** 0.5 if score_divisor is None else score_divisor
        columns = page_table.shape[1] * compressed_k_cache.shape[1]
        if max_columns is not None:
            columns = max(1, min(columns, int(max_columns)))
        logits = torch.empty(
            (q.shape[0], columns), dtype=torch.float32, device=q.device
        )
        visible_groups = torch.empty(q.shape[0], dtype=torch.int32, device=q.device)
        qsa_paged_mqa_logits_flydsl(
            q,
            compressed_k_cache,
            page_table,
            token_to_request,
            query_positions,
            context_lens,
            compress_ratio,
            float(divisor),
            logits,
            visible_groups,
            row_starts,
        )
        return logits, visible_groups
    return _triton_qsa_paged_mqa_logits(
        q,
        compressed_k_cache,
        page_table,
        token_to_request,
        query_positions,
        context_lens,
        compress_ratio,
        score_divisor,
        max_columns,
        row_starts,
        compressed_k_scale=compressed_k_scale,
        stacked_decode=stacked_decode,
    )


def qsa_select_paged_tokens(
    q: torch.Tensor,
    compressed_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_request: torch.Tensor,
    query_positions: torch.Tensor,
    context_lens: torch.Tensor,
    token_topk: int,
    compress_ratio: int = 4,
    out: torch.Tensor | None = None,
    logits_workspace_bytes: int = DEFAULT_LOGITS_WORKSPACE_BYTES,
    max_seq_len: int | None = None,
    allow_flydsl: bool = False,
    compressed_k_scale: torch.Tensor | None = None,
    stacked_decode: bool = False,
) -> torch.Tensor:
    """Score, select and expand in one call.

    With ``allow_flydsl``, a supported indexer shape on gfx942 or gfx950
    calls ``qsa_indexer_block_ids`` and then ``qsa_expand_block_indices``.
    The default, a ``compressed_k_scale``, and every other shape stay on
    the logits path.
    """
    if compress_ratio <= 0 or token_topk <= 0 or token_topk % compress_ratio:
        raise ValueError("token_topk must be positive and divisible by compress_ratio")
    rows = q.shape[0]

    columns = page_table.shape[1] * compressed_k_cache.shape[1]
    if columns < 1:
        raise ValueError("compressed paged-cache capacity must be positive")
    block_topk = min(token_topk // compress_ratio, columns)
    if max_seq_len is not None:
        reachable = (int(max_seq_len) + compress_ratio - 1) // compress_ratio
        bucket = 1 << (max(reachable, 1) - 1).bit_length()
        columns = max(1, min(columns, bucket))
        block_topk = max(1, min(block_topk, bucket))
    output_width = block_topk * compress_ratio + compress_ratio - 1

    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=q.device)
    elif out.shape[0] != rows or out.shape[1] < output_width:
        raise ValueError("out has an invalid shape")
    else:
        out = out[:, :output_width]
    if rows == 0:
        return out

    if (
        allow_flydsl
        and compressed_k_scale is None
        and _qsa_paged is not None
        and _live_flydsl_qsa_arch() is not None
        and _qsa_paged.qsa_indexer_supported(q, compressed_k_cache, page_table) is None
        and _qsa_paged.qsa_indexer_selection_supported(token_topk, compress_ratio)
        is None
    ):
        request_ids = _int32_token_index(token_to_request)
        positions = _int32_token_index(query_positions)
        lengths = _int32_token_index(context_lens)
        block_ids = _qsa_paged.qsa_indexer_block_ids(
            q,
            compressed_k_cache,
            page_table,
            request_ids,
            positions,
            lengths,
        )
        return qsa_expand_selected_blocks(
            block_ids,
            positions,
            lengths,
            request_ids,
            compress_ratio,
            token_topk,
            out,
            output_width=output_width,
        )

    rows_per_chunk = max(1, logits_workspace_bytes // max(columns * 4, 1))
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, rows)
        row_slice = slice(row_start, row_end)
        row_starts = torch.empty(
            row_end - row_start, dtype=torch.int32, device=q.device
        )
        logits, visible_groups = qsa_paged_mqa_logits(
            q[row_slice],
            compressed_k_cache,
            page_table,
            token_to_request[row_slice],
            query_positions[row_slice],
            context_lens,
            compress_ratio,
            max_columns=columns,
            row_starts=row_starts,
            allow_flydsl=allow_flydsl,
            compressed_k_scale=compressed_k_scale,
            stacked_decode=stacked_decode,
        )
        selected_groups = torch.empty(
            (row_end - row_start, block_topk), dtype=torch.int32, device=q.device
        )
        top_k_per_row_prefill(
            logits,
            row_starts,
            visible_groups,
            selected_groups,
            None,
            logits.shape[0],
            logits.stride(0),
            logits.stride(1),
            block_topk,
            stable=True,
        )
        qsa_expand_block_indices(
            selected_groups,
            query_positions[row_slice],
            context_lens,
            token_to_request[row_slice],
            compress_ratio,
            token_topk,
            out[row_slice],
            output_width=output_width,
        )
    return out


def qsa_sparse_paged_gqa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_request: torch.Tensor,
    softmax_scale: float | None = None,
    kv_splits: int | None = None,
    num_decode_requests: int | None = None,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    allow_flydsl: bool = False,
) -> torch.Tensor:
    """Grouped-query attention restricted to ``logical_indices`` (``-1`` = padding).

    With ``allow_flydsl``, a supported sparse-GQA shape on gfx942 or gfx950
    calls ``flydsl_qsa_paged_gqa``. The default stays on the Triton kernel.
    ``kv_splits``, ``num_decode_requests``, and FP8 ``k_scale`` / ``v_scale``
    stay there too, including when a caller set any of them. Every other
    shape, any other arch, and a missing device do too.
    """
    if (
        allow_flydsl
        and kv_splits is None
        and num_decode_requests is None
        and k_scale is None
        and v_scale is None
        and _qsa_paged is not None
        and _live_flydsl_qsa_arch() is not None
        and _qsa_paged.flydsl_qsa_paged_gqa_supported(
            q, k_cache, v_cache, logical_indices, block_table
        )
        is None
    ):
        return _qsa_paged.flydsl_qsa_paged_gqa(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            _int32_token_index(token_to_request),
            softmax_scale=softmax_scale,
        )
    return _triton_qsa_sparse_paged_gqa(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_request,
        softmax_scale=softmax_scale,
        kv_splits=kv_splits,
        num_decode_requests=num_decode_requests,
        k_scale=k_scale,
        v_scale=v_scale,
    )


def qsa_sparse_prefill_widths() -> tuple[int, ...]:
    """Selection widths (4T + 3 int32 columns) ``qsa_sparse_prefill`` accepts, in
    increasing order; empty where it cannot run (no FlyDSL, or the GPU is not
    gfx942)."""
    available = _HAS_FLYDSL_PREFILL and flydsl_qsa_sparse_prefill_available()
    return SELECTION_WIDTHS if available else ()


def qsa_sparse_prefill_supports_selection(rows: int, width: int) -> bool:
    """Whether ``qsa_sparse_prefill`` takes an int32 [rows, width] selection: the
    width is one of ``qsa_sparse_prefill_widths()`` and the selection spans fewer
    than 2**31 bytes. Lets a caller pick its path before building the selection;
    the remaining inputs are still checked by the call."""
    return bool(
        qsa_sparse_prefill_widths()
    ) and flydsl_qsa_sparse_prefill_supports_selection(rows, width)


def qsa_sparse_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    *,
    query_lens: Sequence[int] | None = None,
    prefix_lens: Sequence[int] | None = None,
    softmax_scale: float | None = None,
    out: torch.Tensor | None = None,
    kv_slots: torch.Tensor | None = None,
    batch_invariant: bool = False,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
    compute: str = "fp8",
) -> torch.Tensor:
    """Sparse prefill/extend attention over packed K/V, or a token pool read through
    kv_slots; FlyDSL on gfx942 only. batch_invariant=True makes each request's result
    independent of the other requests in the call. K/V may be FP8 (dtypes.fp8) with FP32
    k_scale / v_scale per tensor ([1]) or per token and KV head ([N, HK]; [P, HK] with
    kv_slots), computed with FP8 MFMAs (compute="fp8"; per-token V scales clamped to
    [2**-60, 2**60]) or dequantized to BF16 (compute="bf16").

    See ``aiter.ops.flydsl.qsa_sparse_prefill.flydsl_qsa_sparse_prefill``.
    """
    if not _HAS_FLYDSL_PREFILL:
        raise RuntimeError("QSA sparse prefill requires FlyDSL")
    return flydsl_qsa_sparse_prefill(
        q,
        k,
        v,
        indices,
        query_lens=query_lens,
        prefix_lens=prefix_lens,
        softmax_scale=softmax_scale,
        out=out,
        kv_slots=kv_slots,
        batch_invariant=batch_invariant,
        k_scale=k_scale,
        v_scale=v_scale,
        compute=compute,
    )


__all__ = [
    "DEFAULT_LOGITS_WORKSPACE_BYTES",
    "FP4_GROUP",
    "FP8_DTYPE",
    "FP8_MAX",
    "qsa_cache_row_layout",
    "qsa_expand_block_indices",
    "qsa_expand_selected_blocks",
    "qsa_paged_mqa_logits",
    "qsa_select_paged_tokens",
    "qsa_sparse_paged_gqa",
    "qsa_sparse_prefill",
    "qsa_sparse_prefill_supports_selection",
    "qsa_sparse_prefill_widths",
    "qsa_store_quantized_rows",
]
