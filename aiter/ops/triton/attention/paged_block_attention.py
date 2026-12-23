# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math

import torch
import triton

from aiter.ops.triton._triton_kernels.attention.paged_block_attention import (
    _paged_block_attention_kernel,
    _paged_block_attention_reduce_kernel,
)
from aiter.ops.triton.utils.config_utils import (
    load_config_json,
    resolve_config_dir,
    select_leq_config,
)

__all__ = ["paged_block_attention"]

_CONFIG_NAME = "PAGED-BLOCK-ATTENTION"


def _get_config(batch: int) -> dict:
    config_dir = resolve_config_dir("attention", _CONFIG_NAME, backend="triton")
    table = load_config_json(f"{config_dir}/DEFAULT.json", required=False)
    if table is None:
        raise NotImplementedError(f"paged_block_attention has no {config_dir}")
    return select_leq_config(table, batch, prefix="B_LEQ_")


def _validate_inputs(
    q, k, v, k_cache, v_cache, prefix_lens, block_tables, block_rows, window
) -> None:
    if q.ndim != 3 or k.ndim != 3 or k.shape != v.shape:
        raise ValueError(
            "q, k and v must be [batch * block_rows, heads, head_dim], got "
            f"{tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    rows, q_heads, head_dim = q.shape
    kv_heads = k.shape[1]
    if block_rows <= 0 or rows % block_rows:
        raise ValueError(f"rows={rows} must be a multiple of block_rows={block_rows}")
    if (k.shape[0], k.shape[2]) != (rows, head_dim) or q_heads % kv_heads:
        raise ValueError(f"k {tuple(k.shape)} does not match q {tuple(q.shape)}")
    if head_dim & (head_dim - 1):
        raise ValueError(f"head_dim must be a power of two, got {head_dim}")
    if window < block_rows:
        raise ValueError(f"window={window} must be at least block_rows={block_rows}")

    if k_cache.ndim != 4 or k_cache.shape != v_cache.shape:
        raise ValueError(
            "k_cache and v_cache must be [pages, page_size, kv_heads, head_dim], got "
            f"{tuple(k_cache.shape)} and {tuple(v_cache.shape)}"
        )
    if tuple(k_cache.shape[2:]) != (kv_heads, head_dim):
        raise ValueError(f"k_cache {tuple(k_cache.shape)} does not match k")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v, k_cache, v_cache)):
        raise ValueError("q, k, v and the caches must be bfloat16")
    page_strides = (kv_heads * head_dim, head_dim, 1)
    if any(t.stride()[1:] != page_strides for t in (k_cache, v_cache)):
        raise ValueError("a cache page must be contiguous")
    if any(t.stride(-1) != 1 for t in (q, k, v)):
        raise ValueError("the head_dim axis of q, k and v must be contiguous")

    batch = rows // block_rows
    if tuple(prefix_lens.shape) != (batch,):
        raise ValueError(f"prefix_lens must be [{batch}], got {prefix_lens.shape}")
    if block_tables.ndim != 2 or block_tables.shape[0] != batch:
        raise ValueError(f"block_tables must be [{batch}, max_pages]")
    if block_tables.stride(1) != 1:
        raise ValueError("a block_tables row must be contiguous")


def paged_block_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    prefix_lens: torch.Tensor,
    block_tables: torch.Tensor,
    block_rows: int,
    window: int,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Attention of a drafted block over its paged prefix and over itself.

    Each request has ``block_rows`` query rows at positions ``P .. P +
    block_rows - 1``, with ``P = prefix_lens[request]``. Row ``r`` attends the
    cached keys in ``[P + r - window + 1, P)`` and all keys of its own block.
    The block's keys and values come from ``k`` and ``v``. The op does not write
    them to the cache.

    Args:
        q: ``[batch * block_rows, q_heads, head_dim]``.
        k, v: ``[batch * block_rows, kv_heads, head_dim]``. ``q_heads`` must be
            a multiple of ``kv_heads``. ``q``, ``k`` and ``v`` can be strided on
            the first two axes.
        k_cache, v_cache: ``[pages, page_size, kv_heads, head_dim]``.
        prefix_lens: ``[batch]`` integers, the cached tokens of each request. It
            can be strided, for example ``positions[::block_rows]``.
        block_tables: ``[batch, max_pages]`` integers. Entries after the prefix
            are not read.
        block_rows: Rows of a block.
        window: Sliding window, at least ``block_rows``.
        softmax_scale: Default ``head_dim ** -0.5``.

    Returns:
        A contiguous tensor with the shape and dtype of ``q``.

    The op supports bfloat16 on the architectures that have a config.
    """
    _validate_inputs(
        q, k, v, k_cache, v_cache, prefix_lens, block_tables, block_rows, window
    )
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    if out.numel() == 0:
        return out

    rows, q_heads, head_dim = q.shape
    kv_heads = k.shape[1]
    group = q_heads // kv_heads
    batch = rows // block_rows
    page_size = k_cache.shape[1]
    if softmax_scale is None:
        softmax_scale = head_dim**-0.5

    config = _get_config(batch)
    splits = config.pop("NUM_SPLITS")
    reduce_warps = config.pop("reduce_num_warps")
    block_m = config.pop("BLOCK_M")
    block_n = config.pop("BLOCK_N")
    if (block_rows * group) % block_m:
        raise ValueError(
            f"block_rows * group = {block_rows * group} must be a multiple of {block_m}"
        )
    if page_size % block_n:
        raise ValueError(f"page_size={page_size} must be a multiple of {block_n}")

    if splits == 1:
        partial, peak, denom = out, None, None
    else:
        shape = (batch, kv_heads, block_rows * group, splits)
        partial = torch.empty((*shape, head_dim), dtype=torch.float32, device=q.device)
        peak = torch.empty(shape, dtype=torch.float32, device=q.device)
        denom = torch.empty(shape, dtype=torch.float32, device=q.device)

    shape_args = {
        "BLOCK_ROWS": block_rows,
        "GROUP": group,
        "KV_HEADS": kv_heads,
        "HEAD_DIM": head_dim,
        "NUM_SPLITS": splits,
    }
    _paged_block_attention_kernel[
        (batch, kv_heads * (block_rows * group // block_m), splits)
    ](
        q,
        k,
        v,
        k_cache,
        v_cache,
        prefix_lens,
        block_tables,
        partial,
        peak,
        denom,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        k_cache.stride(0),
        v_cache.stride(0),
        prefix_lens.stride(0),
        block_tables.stride(0),
        SCALE=softmax_scale * math.log2(math.e),
        PAGE_SIZE=page_size,
        WINDOW=window,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_L=max(16, triton.next_power_of_2(block_rows)),
        **shape_args,
        **config,
    )
    if splits > 1:
        _paged_block_attention_reduce_kernel[(rows * q_heads,)](
            partial, peak, denom, out, **shape_args, num_warps=reduce_warps
        )
    return out
