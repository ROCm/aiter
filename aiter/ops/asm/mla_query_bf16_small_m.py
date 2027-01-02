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

_NAME = "mla_query_bf16_small_m"
_CO = os.path.join(AITER_ASM_DIR, "gfx942", _NAME, f"{_NAME}.co")
_MAX_M = 16
_HIDDEN, _Q_RANK, _HEADS, _DIM, _ROPE_DIM = 5120, 1280, 64, 512, 64
_PACKED_A, _PACKED_B, _SCRATCH = 9461760, 43515904, 90112
_ROW_BYTES = 584


class _Args(ctypes.Structure):
    _fields_: ClassVar = [
        ("weight_a", ctypes.c_void_p),
        ("weight_b", ctypes.c_void_p),
        ("x", ctypes.c_void_p),
        ("q_norm", ctypes.c_void_p),
        ("kv_norm", ctypes.c_void_p),
        ("cos_sin", ctypes.c_void_p),
        ("positions", ctypes.c_void_p),
        ("slots", ctypes.c_void_p),
        ("cache", ctypes.c_void_p),
        ("q", ctypes.c_void_p),
        ("q_lora", ctypes.c_void_p),
        ("scratch", ctypes.c_void_p),
        ("m", ctypes.c_uint32),
        ("num_slots", ctypes.c_uint32),
        ("block_size", ctypes.c_uint32),
        ("block_stride", ctypes.c_uint32),
        ("eps", ctypes.c_float),
    ]


class _PackArgs(ctypes.Structure):
    _fields_: ClassVar = [
        ("weight", ctypes.c_void_p),
        ("packed", ctypes.c_void_p),
        ("inexact", ctypes.c_void_p),
    ]


def _launch(kernel: str, groups: int, threads: int, args, device: int):
    with device_guard(device):
        launch_co(
            get_function(_CO, f"{_NAME}_{kernel}", device),
            (groups, 1, 1),
            (threads, 1, 1),
            args,
            stream=current_raw_stream(device),
        )


def _plain(t: torch.Tensor, shape: tuple, dtype: torch.dtype) -> bool:
    return (
        tuple(t.shape) == shape
        and t.dtype == dtype
        and t.is_cuda
        and t.is_contiguous()
        and t.data_ptr() % 8 == 0
    )


def mla_query_bf16_small_m_supports(m: int, hidden: int, heads: int) -> bool:
    return (
        1 <= m <= _MAX_M
        and (hidden, heads) == (_HIDDEN, _HEADS)
        and get_gfx_runtime() == "gfx942"
        and get_cu_num() == 304
    )


def mla_query_bf16_small_m_pack(weight: torch.Tensor) -> torch.Tensor | None:
    n = _Q_RANK + _DIM
    if not (
        mla_query_bf16_small_m_supports(1, _HIDDEN, _HEADS)
        and _plain(weight, (n, _HIDDEN), torch.bfloat16)
    ):
        return None
    packed = torch.zeros(_PACKED_A, dtype=torch.uint8, device=weight.device)
    inexact = torch.zeros(1, dtype=torch.int32, device=weight.device)
    args = _PackArgs(weight.data_ptr(), packed.data_ptr(), inexact.data_ptr())
    _launch("pack", n * _HIDDEN >> 15, 256, args, weight.device.index)
    return None if inexact.item() else packed


def mla_query_bf16_small_m_scratch(device: torch.device) -> torch.Tensor:
    return torch.zeros(_SCRATCH, dtype=torch.uint8, device=device)


def mla_query_bf16_small_m(
    x: torch.Tensor,
    packed_a: torch.Tensor,
    packed_b: torch.Tensor,
    q_norm: torch.Tensor,
    kv_norm: torch.Tensor,
    eps: float,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    block_size: int,
    scratch: torch.Tensor,
    q_lora: torch.Tensor | None = None,
) -> torch.Tensor:
    """A scratch serves one stream. No kernel for a weight `pack` returns None for."""
    m = x.shape[0]
    ptrs = (packed_a, packed_b, x, q_norm, kv_norm, cos_sin, positions, slots, cache)
    outs = (scratch,) if q_lora is None else (scratch, q_lora)
    devices = {t.device for t in (*ptrs, *outs)}
    if not (
        mla_query_bf16_small_m_supports(m, x.shape[-1], _HEADS)
        and len(devices) == 1
        and _plain(x, (m, _HIDDEN), torch.bfloat16)
        and _plain(q_norm, (_Q_RANK,), torch.bfloat16)
        and _plain(kv_norm, (_DIM,), torch.bfloat16)
        and _plain(cos_sin, (cos_sin.shape[0], _ROPE_DIM), torch.float32)
        and _plain(positions, (m,), torch.int64)
        and _plain(slots, (min(slots.numel(), m),), torch.int64)
        and cache.dim() == 2
        and cache.dtype == torch.uint8
        and cache.is_cuda
        and cache.stride(1) == 1
        and cache.shape[1] >= block_size * _ROW_BYTES
        and cache.stride(0) < 1 << 32
        and (cache.data_ptr() | cache.stride(0)) % 8 == 0
        and (packed_a.numel(), packed_b.numel()) == (_PACKED_A, _PACKED_B)
        and scratch.numel() == _SCRATCH
        and (q_lora is None or _plain(q_lora, (m, _Q_RANK), torch.bfloat16))
    ):
        raise ValueError(
            f"{_NAME}: unsupported x {tuple(x.shape)} {x.dtype}, "
            f"cache {tuple(cache.shape)} {cache.stride()} {cache.dtype} or "
            f"devices {devices}"
        )
    q = torch.empty(m, _HEADS, _DIM, dtype=x.dtype, device=x.device)
    args = _Args(
        *(t.data_ptr() for t in (*ptrs, q)),
        None if q_lora is None else q_lora.data_ptr(),
        scratch.data_ptr(),
        m,
        slots.numel(),
        block_size,
        cache.stride(0),
        eps,
    )
    _launch(f"m{8 if m <= 8 else 16}", 299, 512, args, x.device.index)
    return q
