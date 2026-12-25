# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""QSA indexer on gfx950 with Gluon kernels: block scores and top-k selection.

The kernels are in ``_gluon_kernels/gfx950/attention/qsa_indexer.py``.
``aiter.ops.qsa.qsa_select_paged_tokens`` calls them with
``backend="gluon"``. The scores and the selection have the contract of
``qsa_paged_mqa_logits`` and ``top_k_per_row_prefill`` in that function.
"""

import functools

import torch
import triton

from aiter.ops.triton.attention.qsa import _check_vector
from aiter.ops.triton.utils._triton import arch_info
from aiter.ops.triton.utils.common_utils import needs_int64_offsets
from aiter.ops.triton.utils.config_utils import load_config_json, resolve_config_dir
from aiter.ops.triton.utils.device_info import get_num_xcds

try:  # A Triton without the Gluon AMD API keeps the other kernels.
    from aiter.ops.triton._gluon_kernels.gfx950.attention import (
        qsa_indexer as _gluon_indexer,
    )
except (ImportError, AttributeError):
    _gluon_indexer = None

QSA_INDEXER_GLUON_REQUIREMENT = (
    "gfx950, a Triton with the Gluon CDNA4 API, BF16 q and compressed keys of "
    "head dim 128 (no compressed_k_scale), at most 16 index heads, 16-byte "
    "aligned key rows and pages, a power-of-two page of at least 4 rows, an "
    "int32 page table with contiguous rows, q and the page table each less "
    "than 2 GiB, all on one GPU, and a power-of-two block top-k from 16 to 8192"
)


@functools.cache
def _config() -> dict:
    """`configs/gfx950/gluon/attention/qsa_indexer/DEFAULT.json`."""
    cfg_dir = resolve_config_dir("attention", "QSA-INDEXER", backend="gluon")
    return load_config_json(f"{cfg_dir}/DEFAULT.json")


def _topk_supported(block_topk: int) -> bool:
    return 16 <= block_topk <= _gluon_indexer.MAX_TOPK and not block_topk & (
        block_topk - 1
    )


def qsa_indexer_gluon_supports(
    q: torch.Tensor,
    compressed_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    block_topk: int,
    compressed_k_scale: torch.Tensor | None = None,
) -> bool:
    """Whether the Gluon indexer can score and select for this call (see
    ``QSA_INDEXER_GLUON_REQUIREMENT``)."""
    return _scores_supported(
        q, compressed_k_cache, page_table, compressed_k_scale
    ) and _topk_supported(block_topk)


def _scores_supported(q, compressed_k_cache, page_table, compressed_k_scale) -> bool:
    if _gluon_indexer is None or not _gluon_indexer.GLUON_RUNTIME_OK:
        return False
    if arch_info.get_arch() != "gfx950" or not q.is_cuda:
        return False
    if compressed_k_cache.device != q.device or page_table.device != q.device:
        return False
    if compressed_k_scale is not None or compressed_k_cache.dtype != torch.bfloat16:
        return False
    if q.dtype != torch.bfloat16 or q.ndim != 3 or q.stride(2) != 1:
        return False
    if compressed_k_cache.ndim != 4 or compressed_k_cache.shape[2] != 1:
        return False
    pages, page_size, _, head_dim = compressed_k_cache.shape
    # A missing page reads cache row 0, so the cache must have a page.
    if (
        pages == 0
        or q.shape[2] != 128
        or head_dim != 128
        or compressed_k_cache.stride(3) != 1
        or compressed_k_cache.stride(0) % 8
        or compressed_k_cache.stride(1) % 8
        or compressed_k_cache.data_ptr() % 16
    ):
        return False
    # A page of at least 4 rows keeps each FP32 score row 16-byte aligned: the
    # score width is a multiple of the page, or a power of two.
    if page_size < 4 or page_size & (page_size - 1) or not 0 < q.shape[1] <= 16:
        return False
    if (
        page_table.ndim != 2
        or page_table.dtype != torch.int32
        or page_table.stride(1) != 1
    ):
        return False
    # Buffer loads use 32-bit byte offsets, and slot ids are int32.
    return not needs_int64_offsets(q, page_table) and pages * page_size < 2**31


def _check_device(device, **tensors) -> None:
    for name, tensor in tensors.items():
        if tensor.device != device:
            raise ValueError(f"{name} must be on {device}")


def qsa_index_scores(
    q: torch.Tensor,
    compressed_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_request: torch.Tensor,
    query_positions: torch.Tensor,
    context_lens: torch.Tensor,
    logits: torch.Tensor,
    compress_ratio: int = 4,
    score_divisor: float | None = None,
    large_tile: bool = False,
) -> torch.Tensor:
    """Score compressed key groups with the gfx950 Gluon kernel.

    Writes ``sum_h relu(q_h . k) / score_divisor`` into ``logits``
    ``[tokens, columns]`` FP32 for each visible group of a row. The visible
    group count is ``min((position + 1) // ratio, context // ratio)``, and 0
    for a row whose request is outside ``context_lens``. The other columns
    keep their values. A page table entry outside the cache gives a score
    of 0.

    Args are those of ``qsa_paged_mqa_logits``. ``score_divisor`` is
    ``sqrt(head_dim)`` when None. ``large_tile`` uses the tile of large
    batches, so all row chunks of one batch use one tile. Each request should
    have contiguous rows in ``token_to_request``: a request with separate
    runs of rows reads its keys once for each run. ``logits`` has at most
    ``page_table.shape[1] * page_size`` columns.

    Raises ValueError for a call that ``qsa_indexer_gluon_supports`` rejects.
    """
    if not _scores_supported(q, compressed_k_cache, page_table, None):
        raise ValueError(
            f"The Gluon QSA indexer requires {QSA_INDEXER_GLUON_REQUIREMENT}"
        )
    if compress_ratio <= 0:
        raise ValueError("compress_ratio must be positive")
    rows, num_heads, head_dim = q.shape
    _check_vector("token_to_request", token_to_request, rows)
    _check_vector("query_positions", query_positions, rows)
    _check_vector("context_lens", context_lens, page_table.shape[0])
    _check_device(
        q.device,
        token_to_request=token_to_request,
        query_positions=query_positions,
        context_lens=context_lens,
        logits=logits,
    )
    if (
        logits.dtype != torch.float32
        or logits.ndim != 2
        or logits.shape[0] != rows
        or logits.stride(1) != 1
    ):
        raise ValueError("logits must be FP32 [tokens, columns] with contiguous rows")
    if needs_int64_offsets(logits):
        raise ValueError("logits must span less than 2 GiB")
    # A column after the page table row would read the row of the next request.
    if logits.shape[1] > page_table.shape[1] * compressed_k_cache.shape[1]:
        raise ValueError(
            "logits must have at most page_table.shape[1] * page_size columns"
        )
    num_blocks = logits.shape[1]
    if rows == 0 or num_blocks == 0:
        return logits
    divisor = head_dim**0.5 if score_divisor is None else score_divisor
    if divisor <= 0:
        raise ValueError("score_divisor must be positive")

    config = _config()["scores"]
    large = large_tile or rows >= config["large_rows"]
    heads_pad = triton.next_power_of_2(num_heads)
    block_m = config["large_block_m"] if large else config["block_m"]
    block_q = max(1, block_m // heads_pad)
    block_n = config["block_n"]
    num_xcds = get_num_xcds()
    row_tiles = triton.cdiv(rows, block_q)
    col_splits = min(
        triton.cdiv(num_blocks, block_n),
        triton.cdiv(config["target_programs"], row_tiles),
    )
    # The program id maps splits to XCDs, so splits are a multiple of the XCDs.
    col_splits = triton.cdiv(col_splits, num_xcds) * num_xcds
    _gluon_indexer._qsa_index_scores_gluon_kernel[(row_tiles * col_splits,)](
        q,
        compressed_k_cache,
        page_table,
        token_to_request,
        query_positions,
        context_lens,
        logits,
        rows,
        num_blocks,
        col_splits,
        context_lens.shape[0],
        compressed_k_cache.shape[0],
        float(divisor),
        q.stride(0),
        q.stride(1),
        compressed_k_cache.stride(0),
        compressed_k_cache.stride(1),
        page_table.stride(0),
        logits.stride(0),
        NUM_HEADS=num_heads,
        HEADS_PAD=heads_pad,
        HEAD_DIM=head_dim,
        HEAD_DIM_PAD=max(32, triton.next_power_of_2(head_dim)),
        PAGE_SIZE=compressed_k_cache.shape[1],
        RATIO=compress_ratio,
        BLOCK_Q=block_q,
        BLOCK_N=block_n,
        NUM_STAGES=config["num_stages"],
        CHUNK_TILES=config["large_chunk_tiles"] if large else config["chunk_tiles"],
        NUM_XCDS=num_xcds,
        num_warps=config["num_warps"],
    )
    return logits


def qsa_index_topk(
    logits: torch.Tensor,
    token_to_request: torch.Tensor,
    query_positions: torch.Tensor,
    context_lens: torch.Tensor,
    out: torch.Tensor,
    compress_ratio: int = 4,
) -> torch.Tensor:
    """Select the best visible groups of each row with the gfx950 Gluon kernel.

    ``out`` is int32 ``[tokens, block_topk]``. Each row gets the ids of its
    ``min(visible, block_topk)`` highest scores in ascending column order,
    then -1. A row reads only its visible columns of ``logits`` (see
    ``qsa_index_scores``). At the threshold score, ties keep the smaller
    column ids. ``block_topk`` is a power of two from 16 to 8192.

    ``logits`` is FP32 ``[tokens, columns]``. Its rows must be contiguous and
    16-byte aligned. The visible scores must be finite or +inf: the kernel
    does not select -inf and NaN scores. Raises ValueError for other inputs.
    """
    if _gluon_indexer is None or not _gluon_indexer.GLUON_RUNTIME_OK:
        raise ValueError(
            f"The Gluon QSA indexer requires {QSA_INDEXER_GLUON_REQUIREMENT}"
        )
    rows = logits.shape[0]
    block_topk = out.shape[1]
    if arch_info.get_arch() != "gfx950" or not logits.is_cuda:
        raise ValueError("The Gluon QSA top-k requires gfx950 and GPU tensors")
    if out.dtype != torch.int32 or out.ndim != 2 or out.shape[0] != rows:
        raise ValueError("out must be int32 [tokens, block_topk]")
    if not _topk_supported(block_topk):
        raise ValueError("block_topk must be a power of two from 16 to 8192")
    if compress_ratio <= 0:
        raise ValueError("compress_ratio must be positive")
    if (
        logits.dtype != torch.float32
        or logits.ndim != 2
        or logits.stride(1) != 1
        or logits.stride(0) % 4
        or logits.data_ptr() % 16
        or out.stride(1) != 1
    ):
        raise ValueError(
            "logits must be FP32 with contiguous 16-byte aligned rows, and out "
            "must have contiguous rows"
        )
    _check_vector("token_to_request", token_to_request, rows)
    _check_vector("query_positions", query_positions, rows)
    _check_vector("context_lens", context_lens)
    _check_device(
        logits.device,
        token_to_request=token_to_request,
        query_positions=query_positions,
        context_lens=context_lens,
        out=out,
    )
    if rows == 0:
        return out

    config = _config()["topk"]
    num_warps = (
        config["large_num_warps"]
        if rows >= config["large_rows"]
        else config["num_warps"]
    )
    group = min(config["max_group"], max(1, config["list_size"] // (2 * block_topk)))
    cap = max(config["list_size"], 2 * block_topk * group)
    _gluon_indexer._qsa_index_topk_gluon_kernel[(rows,)](
        logits,
        token_to_request,
        query_positions,
        context_lens,
        out,
        logits.shape[1],
        logits.stride(0),
        out.stride(0),
        context_lens.shape[0],
        RATIO=compress_ratio,
        TOPK=block_topk,
        GROUP=group,
        LIST_VEC=cap // (64 * num_warps),
        GROUP_UNROLL=config["group_unroll"] if rows < config["unroll_rows"] else 1,
        num_warps=num_warps,
    )
    return out


def qsa_select_groups(
    q: torch.Tensor,
    compressed_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_request: torch.Tensor,
    query_positions: torch.Tensor,
    context_lens: torch.Tensor,
    out: torch.Tensor,
    columns: int,
    compress_ratio: int,
    logits_workspace_bytes: int,
    score_divisor: float | None = None,
) -> torch.Tensor:
    """Score ``columns`` groups and select the best into ``out`` (int32
    ``[tokens, block_topk]``), with the gfx950 Gluon kernels.

    The FP32 scores of a chunk of rows stay within ``logits_workspace_bytes``.
    See ``qsa_index_scores`` and ``qsa_index_topk`` for the arguments, the
    result and the limits.
    """
    rows = q.shape[0]
    if columns < 1:
        raise ValueError("columns must be positive")
    if rows == 0:
        return out
    rows_per_chunk = max(1, min(rows, logits_workspace_bytes // (columns * 4)))
    logits = torch.empty(
        (rows_per_chunk, columns), dtype=torch.float32, device=q.device
    )
    large_tile = rows >= _config()["scores"]["large_rows"]
    for start in range(0, rows, rows_per_chunk):
        end = min(rows, start + rows_per_chunk)
        chunk = logits[: end - start]
        qsa_index_scores(
            q[start:end],
            compressed_k_cache,
            page_table,
            token_to_request[start:end],
            query_positions[start:end],
            context_lens,
            chunk,
            compress_ratio,
            score_divisor,
            large_tile=large_tile,
        )
        qsa_index_topk(
            chunk,
            token_to_request[start:end],
            query_positions[start:end],
            context_lens,
            out[start:end],
            compress_ratio,
        )
    return out
