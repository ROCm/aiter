# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import ctypes
import os
from typing import ClassVar

import torch

from aiter.jit.core import AITER_ASM_DIR
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    launch_co,
)

_NAME = "paged_mqa_scores"
_CO = os.path.join(AITER_ASM_DIR, "gfx942", _NAME, f"{_NAME}.co")
_HEADS, _DIM, _PAGE, _CANDIDATES = 32, 128, 64, 2048
_MAX_ROWS_SELECT, _MAX_ROWS_LISTED, _MAX_KEYS = 256, 60, 1 << 20
_SPLIT_GROUPS = 8


class _Args(ctypes.Structure):
    _fields_: ClassVar = [
        ("context_lens", ctypes.c_void_p),
        ("kv_indices", ctypes.c_void_p),
        ("q_fp8", ctypes.c_void_p),
        ("weights", ctypes.c_void_p),
        ("kv_cache", ctypes.c_void_p),
        ("workspace", ctypes.c_void_p),
        ("rows_splits", ctypes.c_uint32),
        ("table_stride", ctypes.c_uint32),
        ("out_logits", ctypes.c_void_p),
        ("out_stride", ctypes.c_uint32),
        ("page_stride", ctypes.c_uint32),
        ("candidates", ctypes.c_void_p),
        ("workspace_stride", ctypes.c_uint32),
        ("max_len", ctypes.c_uint32),
    ]


def _plain(t: torch.Tensor, shape: tuple, dtype: torch.dtype, align: int = 16) -> bool:
    return (
        tuple(t.shape) == shape
        and t.dtype == dtype
        and t.is_cuda
        and t.is_contiguous()
        and t.data_ptr() % align == 0
    )


def _row_bytes(max_len: int) -> int:
    return 4096 + -(-max_len // 131072) * 65536


def paged_mqa_scores_supports(
    rows: int, heads: int, page: int, max_len: int, select: bool
) -> bool:
    return (
        1 <= rows <= (_MAX_ROWS_SELECT if select else _MAX_ROWS_LISTED)
        and (heads, page) == (_HEADS, _PAGE)
        and 1 <= max_len <= _MAX_KEYS
        and get_gfx_runtime() == "gfx942"
        and get_cu_num() == 304
    )


def paged_mqa_scores_workspace(
    rows: int, max_len: int, device: torch.device
) -> torch.Tensor:
    return torch.zeros(rows, _row_bytes(max_len), dtype=torch.uint8, device=device)


def paged_mqa_scores(
    q_fp8: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    out_logits: torch.Tensor,
    context_lens: torch.Tensor,
    kv_indices: torch.Tensor,
    max_len: int,
    candidates: torch.Tensor,
    select: bool,
    workspace: torch.Tensor | None = None,
) -> torch.Tensor:
    """`paged_mqa_logits` for decode, joined with the candidate-block step."""
    rows, page = q_fp8.shape[0], kv_cache.shape[1]
    tensors = q_fp8, kv_cache, weights, out_logits, context_lens, kv_indices, candidates
    devices = {t.device for t in tensors}
    if not (
        paged_mqa_scores_supports(rows, _HEADS, page, max_len, select)
        and _plain(q_fp8, (rows, 1, _HEADS, _DIM), torch.float8_e4m3fnuz)
        and _plain(weights, (rows, _HEADS), torch.float32)
        and _plain(context_lens, (rows,), torch.int32, align=4)
        and _plain(candidates, (rows, _CANDIDATES), torch.int32)
        and out_logits.dtype == torch.float32
        and out_logits.shape[0] == rows
        and out_logits.shape[1] >= max_len
        and out_logits.stride(1) == 1
        and out_logits.stride(0) >= max_len
        and kv_cache.dtype == torch.uint8
        and kv_cache.shape[2:] == (1, _DIM + 4)
        and (kv_cache.stride(1), kv_cache.stride(3)) == (_DIM + 4, 1)
        and kv_cache.stride(0) % 16 == kv_cache.data_ptr() % 16 == 0
        and kv_cache.stride(0) < 1 << 32
        and kv_indices.dtype == torch.int32
        and kv_indices.shape[0] == rows
        and kv_indices.shape[1] * page >= max_len
        and kv_indices.stride(1) == 1
        and kv_indices.stride(0) >= kv_indices.shape[1]
        and len(devices) == 1
    ):
        raise ValueError(
            f"{_NAME}: unsupported q {tuple(q_fp8.shape)}, page {page} or devices {devices}"
        )
    if select and not (
        workspace is not None
        and workspace.device == q_fp8.device
        and workspace.shape[0] >= rows
        and _plain(workspace, tuple(workspace.shape), torch.uint8)
        and workspace.stride(0) >= _row_bytes(max_len)
        and workspace.stride(0) % 4096 == 0
    ):
        raise ValueError(f"{_NAME}: `select` needs a workspace for this batch")
    splits = 304 // rows
    if rows < 4:
        splits -= splits % _SPLIT_GROUPS
    args = _Args(
        context_lens.data_ptr(),
        kv_indices.data_ptr(),
        q_fp8.data_ptr(),
        weights.data_ptr(),
        kv_cache.data_ptr(),
        workspace.data_ptr() if select else 0,
        rows | splits << 10,
        kv_indices.stride(0),
        out_logits.data_ptr(),
        out_logits.stride(0),
        kv_cache.stride(0),
        candidates.data_ptr(),
        workspace.stride(0) if select else 0,
        max_len,
    )
    device = q_fp8.device.index
    with device_guard(device):
        launch_co(
            get_function(
                _CO, f"{_NAME}_p64_{'select' if select else 'within'}", device
            ),
            (rows, splits, 1),
            (512, 1, 1),
            args,
            stream=current_raw_stream(device),
        )
    return out_logits
