# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""96-head MLA decode with an FP8 KV cache on gfx942. Heads 96-127 are undefined padding."""

import ctypes
import os
from typing import ClassVar

import torch

import aiter
from aiter.jit.core import AITER_ASM_DIR
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    launch_co,
)
from aiter.utility import dtypes

_NAME = "mla_decode_96h"
_DIR = os.path.join(AITER_ASM_DIR, "gfx942", _NAME)
_HEADS, _PADDED, _RANK, _ROPE, _V_DIM, _Q_RANK = 96, 128, 512, 64, 128, 1536
_DIM = _RANK + _ROPE
_MAX_ROWS = 16
_BF16 = torch.bfloat16


def _pointers(*names: str) -> list:
    return [(name, ctypes.c_void_p) for name in names]


def _words(*names: str) -> list:
    return [(name, ctypes.c_uint32) for name in names]


def _slots(*fields: tuple) -> list:
    return [
        pair
        for name, kind in fields
        for pair in (
            (name, kind),
            (f"_after_{name}", ctypes.c_char * (16 - ctypes.sizeof(kind))),
        )
    ]


class _QueryArgs(ctypes.Structure):
    _fields_: ClassVar = [
        *_pointers("weight", "q_c", "kv_c", "k_pe", "q", "cache", "slots"),
        *_pointers("q_scale", "kv_scale", "q_norm", "kv_norm"),
        ("q_eps", ctypes.c_float),
        ("kv_eps", ctypes.c_float),
        *_words("m", "q_c_stride", "kv_c_stride", "k_pe_stride", "q_stride"),
    ]


class _AttendArgs(ctypes.Structure):
    _pack_ = 1
    _layout_ = "ms"
    _fields_: ClassVar = [
        *_slots(
            *_pointers("partial_out", "partial_lse", "q", "kv", "kv_indptr"),
            *_pointers("kv_indices", "last_page_lens"),
            ("sm_scale", ctypes.c_float),
            *_words("max_seqlen_q", "page_size", "q_stride", "kv_stride", "last_page"),
            *_pointers("qo_indptr"),
        ),
        *_pointers("work_indptr", "work_info_set"),
        *_slots(
            *_pointers("out", "q_scale", "kv_scale"),
            *_words("out_is_bf16"),
            *_pointers("final_lse", "g_kv_indptr"),
            *_words("cp_world_size", "cp_rank"),
        ),
    ]


class _ReduceArgs(ctypes.Structure):
    _fields_: ClassVar = [
        *_pointers("partial_out", "partial_lse", "out", "indptr", "partial_map"),
        *_words("m", "heads"),
    ]


class _GateArgs(ctypes.Structure):
    _fields_: ClassVar = [
        *_pointers("weight", "x", "gate", "out"),
        *_words("m", "x_stride", "gate_stride", "out_stride"),
    ]


def _launch(co: str, kernel: str, groups: int, items: int, args, device: int):
    with device_guard(device):
        launch_co(
            get_function(
                os.path.join(_DIR, f"{_NAME}_{co}.co"), f"{_NAME}_{kernel}", device
            ),
            (groups, 1, 1),
            (items, 1, 1),
            args,
            stream=current_raw_stream(device),
        )


def _is(t: torch.Tensor, dtype: torch.dtype, *shape: int, rows: bool = False) -> bool:
    return (
        t.is_cuda
        and t.dtype == dtype
        and tuple(t.shape) == shape
        and t.data_ptr() % 8 == 0
        and (t[:1] if rows else t).is_contiguous()
    )


def _is_scale(t: torch.Tensor) -> bool:
    return t.is_cuda and t.dtype == torch.float32 and t.numel() == 1


def _check(name: str, ok: bool, *tensors: torch.Tensor) -> None:
    if not ok or len({t.device for t in tensors}) != 1:
        raise ValueError(
            f"{name}: unsupported "
            + ", ".join(f"{tuple(t.shape)} {t.dtype} {t.device}" for t in tensors)
        )


def mla_decode_96h_supports(heads: int, kv_lora_rank: int) -> bool:
    return (
        (heads, kv_lora_rank) == (_HEADS, _RANK)
        and get_gfx_runtime() == "gfx942"
        and get_cu_num() == 304
    )


def mla_decode_96h_ends_support(
    m: int, heads: int, kv_lora_rank: int, q_lora_rank: int, v_head_dim: int
) -> bool:
    return (
        1 <= m <= _MAX_ROWS
        and (q_lora_rank, v_head_dim) == (_Q_RANK, _V_DIM)
        and mla_decode_96h_supports(heads, kv_lora_rank)
    )


def mla_decode_96h_query(
    q_c: torch.Tensor,
    kv_c: torch.Tensor,
    k_pe: torch.Tensor,
    weight: torch.Tensor,
    q_norm: torch.Tensor,
    kv_norm: torch.Tensor,
    q_eps: float,
    kv_eps: float,
    cache: torch.Tensor,
    slots: torch.Tensor,
    q_scale: torch.Tensor,
    kv_scale: torch.Tensor,
) -> torch.Tensor:
    m = q_c.shape[0]
    tensors = (weight, q_c, kv_c, k_pe, cache, slots, q_scale, kv_scale)
    _check(
        "mla_decode_96h_query",
        mla_decode_96h_ends_support(m, _HEADS, _RANK, _Q_RANK, _V_DIM)
        and _is(q_c, _BF16, m, _Q_RANK, rows=True)
        and _is(kv_c, _BF16, m, _RANK, rows=True)
        and _is(k_pe, _BF16, m, _ROPE, rows=True)
        and _is(weight, _BF16, _HEADS * _DIM, _Q_RANK)
        and _is(q_norm, _BF16, _Q_RANK)
        and _is(kv_norm, _BF16, _RANK)
        and _is(cache, dtypes.fp8, cache.shape[0], _DIM)
        and _is(slots, torch.int64, m)
        and _is_scale(q_scale)
        and _is_scale(kv_scale),
        *(*tensors, q_norm, kv_norm),
    )
    q = torch.empty(m, _PADDED, _DIM, dtype=dtypes.fp8, device=q_c.device)
    tensors = (*tensors[:4], q, *tensors[4:], q_norm, kv_norm)
    args = _QueryArgs(
        *(t.data_ptr() for t in tensors),
        q_eps,
        kv_eps,
        m,
        *(2 * t.stride(0) for t in (q_c, kv_c, k_pe)),
        q.stride(0),
    )
    _launch("query", "query", 288, 512, args, q_c.device.index)
    return q


def _reduce_rows(m: int, tiles: int) -> int:
    if m > 128 or tiles * _PADDED <= 16 * get_cu_num():
        return 0
    return 1 if m == 1 else 4


def mla_decode_96h(
    q: torch.Tensor,
    kv: torch.Tensor,
    out: torch.Tensor,
    kv_indices: torch.Tensor,
    work_indptr: torch.Tensor,
    work_info_set: torch.Tensor,
    reduce_indptr: torch.Tensor,
    reduce_final_map: torch.Tensor,
    reduce_partial_map: torch.Tensor,
    sm_scale: float,
    q_scale: torch.Tensor,
    kv_scale: torch.Tensor,
) -> torch.Tensor:
    m, dev = q.shape[0], q.device.index
    plan = (kv_indices, work_indptr, work_info_set)
    plan += (reduce_indptr, reduce_final_map, reduce_partial_map)
    _check(
        "mla_decode_96h",
        mla_decode_96h_supports(_HEADS, _RANK)
        and _is(q, dtypes.fp8, m, _PADDED, _DIM)
        and _is(kv, dtypes.fp8, kv.shape[0], _DIM)
        and _is(out, _BF16, m, _PADDED, _RANK)
        and all(t.dtype == torch.int32 and t.is_contiguous() for t in plan)
        and work_info_set.shape[-1] == 8
        and _is_scale(q_scale)
        and _is_scale(kv_scale),
        *(q, kv, out, q_scale, kv_scale, *plan),
    )
    parts = reduce_partial_map.shape[0]
    options = {"dtype": torch.float32, "device": q.device}
    partial_out = torch.empty(parts, 1, _PADDED, _RANK, **options)
    partial_lse = torch.empty(parts, 1, _PADDED, 1, **options)
    args = _AttendArgs(
        partial_out=partial_out.data_ptr(),
        partial_lse=partial_lse.data_ptr(),
        q=q.data_ptr(),
        kv=kv.data_ptr(),
        kv_indices=kv_indices.data_ptr(),
        sm_scale=sm_scale,
        page_size=1,
        q_stride=_PADDED * _DIM,
        kv_stride=_DIM,
        work_indptr=work_indptr.data_ptr(),
        work_info_set=work_info_set.data_ptr(),
        out=out.data_ptr(),
        q_scale=q_scale.data_ptr(),
        kv_scale=kv_scale.data_ptr(),
        out_is_bf16=1,
        cp_world_size=1,
    )
    _launch("attend", "attend", work_indptr.shape[0] - 1, 256, args, dev)
    if rows := _reduce_rows(m, reduce_indptr.shape[0] - 1):
        tensors = (partial_out, partial_lse, out, reduce_indptr, reduce_partial_map)
        args = _ReduceArgs(*(t.data_ptr() for t in tensors), m, _PADDED)
        groups = m * _HEADS * 8 // rows
        _launch("reduce", f"reduce_m{rows}", groups, 64, args, dev)
        return out
    aiter.mla_reduce_v1(
        partial_out,
        partial_lse,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        1,
        get_cu_num(),
        out,
        None,
    )
    return out


def mla_decode_96h_value_gate(
    x: torch.Tensor, kv_b_weight: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    m, n = x.shape[0], _HEADS * _V_DIM
    _check(
        "mla_decode_96h_value_gate",
        mla_decode_96h_ends_support(m, _HEADS, _RANK, _Q_RANK, _V_DIM)
        and x.dim() == 3
        and x.shape[1] >= _HEADS
        and _is(x, _BF16, m, x.shape[1], _RANK, rows=True)
        and _is(kv_b_weight, _BF16, 2 * n, _RANK)
        and _is(gate, _BF16, m, n, rows=True),
        *(x, kv_b_weight, gate),
    )
    out = torch.empty(m, n, dtype=x.dtype, device=x.device)
    args = _GateArgs(
        *(t.data_ptr() for t in (kv_b_weight, x, gate, out)),
        m,
        *(2 * t.stride(0) for t in (x, gate, out)),
    )
    _launch("reduce", "value_gate", 192, 256, args, x.device.index)
    return out
