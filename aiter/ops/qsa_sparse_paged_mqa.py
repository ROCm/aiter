# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""`qsa_sparse_paged_gqa` for one K/V head as a gfx950 HIP kernel."""

import torch

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_gfx_runtime as get_gfx

__all__ = ["qsa_sparse_paged_mqa", "qsa_sparse_paged_mqa_supported"]

_HEADS = (16, 32)
_DIM = 256
_WIDTH = 2048
_MAX_CACHE_ROWS = 1 << 29


@compile_ops(
    "module_qsa_sparse_paged_mqa", fc_name="qsa_sparse_paged_mqa", develop=True
)
def _qsa_sparse_paged_mqa(
    out: torch.Tensor,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_request: torch.Tensor,
    softmax_scale: float,
) -> None: ...


def _is_cache(cache: torch.Tensor) -> bool:
    """Whether the rows of `[pages, page, 1, 256]` are evenly spaced over all
    pages and 16-byte aligned. K and V can be views of one cache."""
    return (
        cache.dtype == torch.bfloat16
        and cache.stride(3) == 1
        and cache.stride(0) == cache.shape[1] * cache.stride(1)
        and cache.stride(1) >= _DIM
        and cache.stride(1) % 8 == 0
        and cache.data_ptr() % 16 == 0
    )


def qsa_sparse_paged_mqa_supported(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
) -> bool:
    """Whether :func:`qsa_sparse_paged_mqa` takes these: gfx950, BF16 q of 16 or
    32 dense heads, BF16 K/V of one head with 256 dims and a page size that is a
    power of two, int32 selections of 2,048 and an int32 block table. The
    arguments have the shapes of `qsa_sparse_paged_gqa`."""
    pages, page, kv_heads, dim = k_cache.shape
    return (
        get_gfx() == "gfx950"
        and q.dtype == torch.bfloat16
        and q.shape[1] in _HEADS
        and q.shape[2] == _DIM
        and q.stride(2) == 1
        and q.stride(1) == _DIM
        and v_cache.shape == k_cache.shape
        and (kv_heads, dim) == (1, _DIM)
        and page & (page - 1) == 0
        and 0 < pages * page <= _MAX_CACHE_ROWS
        and _is_cache(k_cache)
        and _is_cache(v_cache)
        and logical_indices.dtype == torch.int32
        and logical_indices.shape[1] == _WIDTH
        and logical_indices.stride(1) == 1
        and block_table.dtype == torch.int32
        and block_table.numel() > 0
        and block_table.stride(1) == 1
    )


def qsa_sparse_paged_mqa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_request: torch.Tensor,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Attention restricted to `logical_indices` (-1 = padding), in one launch.

    The arguments and the result are those of `qsa_sparse_paged_gqa`:

    - q: BF16 `[tokens, 16 or 32, 256]`.
    - k_cache, v_cache: BF16 `[pages, page, 1, 256]`. They can be views of one
      cache with K and V side by side.
    - logical_indices: int32 `[tokens, 2048]`, positions in the request.
    - block_table: int32 `[requests, pages of a request]`. To select cache rows
      instead of positions, use one request with the table `arange(pages)`.
    - token_to_request: int32 or int64 `[tokens]`.
    - softmax_scale: not negative. None means `256**-0.5`.

    An entry does not count if its position, request or page does not exist. A
    token without entries gives zeros.

    Each token is one workgroup of one wave, which is made for prefill: with 32
    heads the op is faster than the kernels of `qsa_sparse_paged_gqa` from about
    one token for each CU, with 16 heads from about two. Below that they are
    faster, because they split a token over CUs.

    Raises RuntimeError if :func:`qsa_sparse_paged_mqa_supported` is false.
    """
    if not qsa_sparse_paged_mqa_supported(
        q, k_cache, v_cache, logical_indices, block_table
    ):
        raise RuntimeError(
            "qsa_sparse_paged_mqa cannot run this call: see "
            "qsa_sparse_paged_mqa_supported"
        )
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    _qsa_sparse_paged_mqa(
        out,
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_request,
        _DIM**-0.5 if softmax_scale is None else float(softmax_scale),
    )
    return out
