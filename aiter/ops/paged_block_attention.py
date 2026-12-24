# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Attention of a drafted block over its paged prefix and over itself (gfx1250 asm)."""

import threading

import torch
from torch import Tensor

from ..jit.core import compile_ops
from ..jit.utils.asm_guard import require_gfx1250_asm

__all__ = ["paged_block_attention_asm"]

_BLOCK_ROWS = 8
_HEAD_DIM = 128

# (largest batch, row tiles of a workgroup, KV splits), measured with 50K prefixes.
_CONFIGS = ((2, 1, 8), (8, 1, 4), (16, 2, 4), (None, 2, 1))
_MAX_SPLIT_BATCH = 16
_WAVES_PER_REQUEST = 32  # 2 KV heads, 4 row tiles, 4 waves
_PART_WORDS = 640  # FP32 partial sums of a wave

# Split counters: the kernels need them at 0 and leave them at 0.
_counters: dict[tuple[int, int | str], Tensor] = {}
_counters_lock = threading.Lock()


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


def _new_counters(device: torch.device) -> Tensor:
    size = _MAX_SPLIT_BATCH * _WAVES_PER_REQUEST
    return torch.zeros(size, dtype=torch.int32, device=device)


def _get_counters(device: torch.device) -> Tensor:
    """Counters of the current stream, or those that all captured graphs share."""
    if torch.cuda.is_current_stream_capturing():
        shared = _counters.get((device.index, "graph"))
        # Without an eager call before, every replay clears its own counters.
        return _new_counters(device) if shared is None else shared
    key = (device.index, torch.cuda.current_stream(device).stream_id)
    counters = _counters.get(key)
    if counters is None:
        with _counters_lock:
            for name in (key, (device.index, "graph")):
                if name not in _counters:
                    _counters[name] = _new_counters(device)
            counters = _counters[key]
        # A graph can replay on another stream before this one has cleared them.
        torch.cuda.current_stream(device).synchronize()
    return counters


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
    B0 or later. Call it once before a CUDA graph capture: otherwise the graph also
    clears a workspace on every replay. Captured graphs of a device share that
    workspace, so two of them must not replay at the same time on different streams.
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
