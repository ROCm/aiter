# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Attention of a drafted block over its paged prefix and over itself (gfx1250 asm)."""

import torch
from torch import Tensor

from ..jit.core import compile_ops
from ..jit.utils.asm_guard import require_gfx1250_asm
from ..utility.graph_alloc import capture_scoped_cache, persistent_alloc

__all__ = ["paged_block_attention_asm"]

_BLOCK_ROWS = 8
_HEAD_DIM = 128

# (largest batch, row tiles of a workgroup, KV splits), measured with 50K prefixes.
_CONFIGS = ((2, 1, 8), (8, 1, 4), (16, 2, 4), (None, 2, 1))
_FULL_MT4_BATCH = 128  # two KV heads per request, one workgroup per WGP on 256 WGPs
_MAX_SPLIT_BATCH = 16
_WAVES_PER_REQUEST = 32  # 2 KV heads, 4 row tiles, 4 waves
_PART_WORDS = 640  # FP32 partial sums of a wave
_COUNTER_STRIDE = 32  # int32 words; separate unrelated atomics by 128 bytes


@compile_ops(
    "module_paged_block_attention_asm",
    fc_name="paged_block_attention_asm",
    ffi_type="ctypes",
)
def _paged_block_attention_asm(
    out: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    prefix_lens: Tensor,
    block_tables: Tensor,
    partials: Tensor | None,
    counters: Tensor | None,
    softmax_scale: float,
    window: int,
    row_tiles: int,
    splits: int,
) -> None: ...


@capture_scoped_cache
def _split_counters(device: torch.device, stream_id: int, capturing: bool) -> Tensor:
    """Counters of the KV splits. The kernels need them at 0 and leave them at 0.

    Launches that can overlap must not share them: a stream has its own, and so has
    each stream of a captured graph, which clears them once per replay.
    ``capturing`` keeps the eager counters of a stream out of its captures.
    """
    del stream_id, capturing  # cache keys
    size = _MAX_SPLIT_BATCH * _WAVES_PER_REQUEST * _COUNTER_STRIDE
    with persistent_alloc(device):
        return torch.zeros(size, dtype=torch.int32, device=device)


def _get_counters(device: torch.device) -> Tensor:
    with torch.cuda.device(device):
        capturing = torch.cuda.is_current_stream_capturing()
    stream_id = torch.cuda.current_stream(device).stream_id
    return _split_counters(device, stream_id, capturing)


def paged_block_attention_asm(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    prefix_lens: Tensor,
    block_tables: Tensor,
    block_rows: int = _BLOCK_ROWS,
    window: int = 2048,
    softmax_scale: float | None = None,
) -> Tensor:
    """Attention of a drafted block over its paged prefix and over itself.

    Each request has 8 query rows at positions ``P .. P + 7``, with ``P =
    prefix_lens[request]``. Row ``r`` attends the cached keys in ``[P + r - window
    + 1, P)`` and all 8 keys of its own block, which come from ``k`` and ``v``. The
    op does not write them to the cache.

    Args:
        q: ``[batch * 8, 16, 128]``.
        k, v: ``[batch * 8, 2, 128]``. ``q``, ``k`` and ``v`` can be strided on the
            first two axes.
        k_cache, v_cache: ``[pages, 64, 2, 128]``, contiguous.
        prefix_lens: ``[batch]`` int32, the cached tokens of each request. It can be
            strided, for example ``positions[::8]``.
        block_tables: ``[batch, max_pages]`` int32 page ids. Entries after the prefix
            are not read.
        block_rows: Rows of a block. Only 8 is supported.
        window: Sliding window, at least 8.
        softmax_scale: Default ``128 ** -0.5``.

    Returns:
        A contiguous tensor with the shape of ``q``.

    ``q``, ``k``, ``v``, the caches and the result are bfloat16. The op needs gfx1250
    B0 or later, and torch 2.10 or later in a CUDA graph capture.
    """
    require_gfx1250_asm("paged_block_attention_asm")
    if block_rows != _BLOCK_ROWS:
        raise ValueError(f"block_rows must be {_BLOCK_ROWS}, got {block_rows}")
    if softmax_scale is None:
        softmax_scale = _HEAD_DIM**-0.5

    # The kernels prefetch a table row up to its stride, which must be mapped.
    end = block_tables.storage_offset() + block_tables.shape[0] * block_tables.stride(0)
    if end * block_tables.itemsize > block_tables.untyped_storage().nbytes():
        block_tables = block_tables.contiguous()

    batch = q.shape[0] // _BLOCK_ROWS
    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    row_tiles, splits = next(
        config[1:] for config in _CONFIGS if config[0] is None or batch <= config[0]
    )
    if batch > 0 and batch % _FULL_MT4_BATCH == 0:
        row_tiles = 4
    partials = counters = None
    if splits > 1 and batch > 0:
        size = batch * _WAVES_PER_REQUEST * splits * _PART_WORDS
        partials = torch.empty(size, dtype=torch.float32, device=q.device)
        counters = _get_counters(q.device)
    _paged_block_attention_asm(
        out,
        q,
        k,
        v,
        k_cache,
        v_cache,
        prefix_lens,
        block_tables,
        partials,
        counters,
        softmax_scale,
        window,
        row_tiles,
        splits,
    )
    return out
