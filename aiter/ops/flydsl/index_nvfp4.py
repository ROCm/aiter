# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host side of the gfx1250 MiniMax-M3 index ops over the NVFP4 index cache
(``index_score_decode``, ``index_score_prefill``): the layout their kernels
read through bare pointers, and the launch."""

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.minimax_m3_index_score import (
    DATA_BYTES,
    HEAD_DIM,
    NVFP4_SCALE_BYTES,
    PAGE,
)
from .kernels.tensor_shim import _run_compiled, current_stream_arg


def _byte_pages(t, row_bytes: int, align: int) -> bool:
    """Bytes ``[pages, PAGE, row_bytes]``, each page contiguous, the pages
    ``align`` bytes aligned (base and stride)."""
    return (
        t.dim() == 3
        and t.element_size() == 1
        and t.shape[1:] == (PAGE, row_bytes)
        and t.stride()[1:] == (row_bytes, 1)
        and t.stride(0) % align == 0
        and t.data_ptr() % align == 0
    )


def nvfp4_index_cache_supported(idx_q, payload, scale) -> bool:
    """gfx1250, a bf16 query ``[rows, heads, 128]`` with unit inner stride on a
    GPU, and the NVFP4 index cache as two byte views on that GPU with the same
    page count: e2m1 pairs ``[pages, 128, 64]``, 16 B aligned, and one E4M3
    scale per 16 values ``[pages, 128, 8]``, 8 B aligned."""
    return (
        get_gfx_runtime() == "gfx1250"
        and idx_q.dim() == 3
        and idx_q.is_cuda
        and idx_q.dtype == torch.bfloat16
        and idx_q.shape[2] == HEAD_DIM
        and idx_q.stride(2) == 1
        and _byte_pages(payload, DATA_BYTES, 16)
        and _byte_pages(scale, NVFP4_SCALE_BYTES, 8)
        and payload.shape[0] == scale.shape[0]
        and payload.device == scale.device == idx_q.device
    )


def int32_meta_supported(dev, *metas) -> bool:
    """Every ``(tensor, rank)`` of ``metas`` is int32 of that rank on ``dev``
    with unit inner stride."""
    return all(
        t.dim() == rank
        and t.dtype == torch.int32
        and t.device == dev
        and (t.shape[-1] <= 1 or t.stride(-1) == 1)
        for t, rank in metas
    )


def launch(compiled, dev, *args) -> None:
    """Launch ``compiled`` on ``dev``'s current stream, under ``dev`` (a launch
    resolves its device from the current one)."""
    with torch.cuda.device(dev):
        _run_compiled(
            compiled, *args, current_stream_arg(dev), specialization_key=(dev.index,)
        )
