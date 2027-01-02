# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Decode index of sparse attention. `select` writes `candidates`, else they limit the keys."""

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

_NAME = "paged_mqa_topk"
_CO = os.path.join(AITER_ASM_DIR, "gfx942", _NAME, f"{_NAME}.co")
_HEADS, _DIM, _K = 32, 128, 512
_CANDIDATES = 2048
_MAX_ROWS, _MAX_KEYS = 256, 131080
_ROW_BYTES = 147968
_KERNELS = {(32, ""): "p32", (64, "select"): "p64_select", (64, "within"): "p64_within"}


class _Args(ctypes.Structure):
    _fields_: ClassVar = [
        ("context_lens", ctypes.c_void_p),
        ("kv_indices", ctypes.c_void_p),
        ("q_fp8", ctypes.c_void_p),
        ("weights", ctypes.c_void_p),
        ("kv_cache", ctypes.c_void_p),
        ("workspace", ctypes.c_void_p),
        ("rows_splits", ctypes.c_uint32),
        ("table_keep", ctypes.c_uint32),
        ("topk", ctypes.c_void_p),
        ("slots", ctypes.c_void_p),
        ("indptr", ctypes.c_void_p),
        ("lens", ctypes.c_void_p),
        ("page_stride", ctypes.c_uint32),
        ("candidates", ctypes.c_void_p),
    ]


def _plain(t: torch.Tensor, shape: tuple, dtype: torch.dtype = torch.uint8) -> bool:
    return (
        tuple(t.shape) == shape
        and t.dtype == dtype
        and t.is_cuda
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
    )


def paged_mqa_topk_supports(
    rows: int, heads: int, page: int, k: int, max_len: int, candidates: str = ""
) -> bool:
    return (
        1 <= rows <= _MAX_ROWS
        and (heads, k) == (_HEADS, _K)
        and 1 <= max_len <= _MAX_KEYS
        and (page, candidates) in _KERNELS
        and get_gfx_runtime() == "gfx942"
        and get_cu_num() == 304
    )


def paged_mqa_topk_workspace(rows: int, device: torch.device) -> torch.Tensor:
    return torch.zeros(rows * _ROW_BYTES + 256, dtype=torch.uint8, device=device)


def paged_mqa_topk(
    q_fp8: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    kv_indices: torch.Tensor,
    max_len: int,
    topk: torch.Tensor,
    workspace: torch.Tensor,
    candidates: torch.Tensor | None = None,
    select: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, page = q_fp8.shape[0], kv_cache.shape[1]
    mode = "" if candidates is None else "select" if select else "within"
    tensors = (q_fp8, kv_cache, weights, context_lens, kv_indices, topk, workspace)
    devices = {t.device for t in (*tensors, *([candidates] if mode else []))}
    if not (
        paged_mqa_topk_supports(rows, _HEADS, page, _K, max_len, mode)
        and _plain(q_fp8, (rows, 1, _HEADS, _DIM), torch.float8_e4m3fnuz)
        and _plain(weights, (rows, _HEADS), torch.float32)
        and _plain(context_lens, (rows,), torch.int32)
        and _plain(topk, (rows, _K), torch.int32)
        and (not mode or _plain(candidates, (rows, _CANDIDATES), torch.int32))
        and _plain(workspace[: rows * _ROW_BYTES + 256], (rows * _ROW_BYTES + 256,))
        and kv_cache.dtype == torch.uint8
        and kv_cache.shape[2:] == (1, _DIM + 4)
        and (kv_cache.stride(1), kv_cache.stride(3)) == (_DIM + 4, 1)
        and kv_cache.stride(0) % 16 == kv_cache.data_ptr() % 16 == 0
        and kv_indices.dtype == torch.int32
        and kv_indices.shape[0] == rows
        and kv_indices.shape[1] * page >= max_len
        and kv_indices.stride(1) == 1
        and kv_indices.stride(0) < 65536
        and len(devices) == 1
    ):
        raise ValueError(f"{_NAME}: unsupported q {tuple(q_fp8.shape)}, page {page}")
    splits = min(128, max(1, 304 // rows))
    keep = max(32, -(-int(2.5 * _K / splits) // 32) * 32)
    keep = min(keep, 4608 // splits // 16 * 16, 1008) // 16
    slots, indptr, lens = (
        torch.empty(n, dtype=torch.int32, device=q_fp8.device)
        for n in (rows * _K, rows + 1, rows)
    )
    args = _Args(
        context_lens.data_ptr(),
        kv_indices.data_ptr(),
        q_fp8.data_ptr(),
        weights.data_ptr(),
        kv_cache.data_ptr(),
        workspace.data_ptr(),
        rows | splits << 10 | splits << 20,
        kv_indices.stride(0) | keep << 16 | keep << 22,
        topk.data_ptr(),
        slots.data_ptr(),
        indptr.data_ptr(),
        lens.data_ptr(),
        kv_cache.stride(0),
        candidates.data_ptr() if mode else 0,
    )
    device = q_fp8.device.index
    with device_guard(device):
        launch_co(
            get_function(_CO, f"{_NAME}_{_KERNELS[page, mode]}", device),
            (rows, splits, 1),
            (512, 1, 1),
            args,
            stream=current_raw_stream(device),
        )
    return slots, indptr, lens
