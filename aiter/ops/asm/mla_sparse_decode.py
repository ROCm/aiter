# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import ctypes
import os
from typing import ClassVar, NamedTuple

import torch

from aiter.jit.core import AITER_ASM_DIR
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    get_gfx_from_device,
    launch_co,
    register_asm_custom_op,
)

_DIR = os.path.join(AITER_ASM_DIR, "gfx942", "mla_sparse_decode")
_NUM_CU = 304
_HEADS = (8, 16, 32, 64, 128)
_MAX_SPLITS = 16
_HEAD_DIM = 448 + 64
_ROW_BYTES = 584
_LOG2_E = 1.4426950408889634


class _MainArgs(ctypes.Structure):
    _fields_: ClassVar = [
        ("main_indptr", ctypes.c_void_p),
        ("extra_indptr", ctypes.c_void_p),
        ("main_indices", ctypes.c_void_p),
        ("extra_indices", ctypes.c_void_p),
        ("q", ctypes.c_void_p),
        ("main_cache", ctypes.c_void_p),
        ("extra_cache", ctypes.c_void_p),
        ("part_acc", ctypes.c_void_p),
        ("part_lse", ctypes.c_void_p),
        ("main_stride", ctypes.c_int64),
        ("extra_stride", ctypes.c_int64),
        ("main_rows", ctypes.c_int32),
        ("extra_rows", ctypes.c_int32),
        ("main_block_log2", ctypes.c_int32),
        ("extra_block_log2", ctypes.c_int32),
        ("num_heads", ctypes.c_int32),
        ("splits", ctypes.c_int32),
        ("scale", ctypes.c_float),
        ("attn_sink", ctypes.c_void_p),
        ("positions", ctypes.c_void_p),
        ("cos_sin", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("cos_sin_stride", ctypes.c_int32),
    ]


assert ctypes.sizeof(_MainArgs) == 160


class _ReduceArgs(ctypes.Structure):
    _fields_: ClassVar = [
        ("part_lse", ctypes.c_void_p),
        ("part_acc", ctypes.c_void_p),
        ("attn_sink", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("positions", ctypes.c_void_p),
        ("cos_sin", ctypes.c_void_p),
        ("num_heads", ctypes.c_int32),
        ("cos_sin_stride", ctypes.c_int32),
    ]


assert ctypes.sizeof(_ReduceArgs) == 56


class _Kernel(NamedTuple):
    name: str
    head_blocks: int
    reduce: bool


def _select(
    heads: int,
    queries: int,
    splits: int,
    rows_per_split: float,
    fp32_weights: bool = False,
) -> _Kernel:
    if heads <= 16:
        if splits == 1:
            return _Kernel("h16_l_out", 1, False)
        return _Kernel("h16_s" if rows_per_split <= 96 else "h16_l", 1, True)
    load = queries * (heads // 16) * splits / _NUM_CU
    if load <= 1 or (1.4 < load <= 2 and splits <= 4 and rows_per_split <= 32):
        return _Kernel("h32_s", 1, True)
    if heads == 32 or load <= 2:
        name = "h32_l_out" if splits == 1 else "h32_l"
        return _Kernel(name, 2, splits > 1)
    full = load <= 16 or rows_per_split <= 32
    few = full and rows_per_split < 2 * load**2
    if splits == 4 and few and not fp32_weights:
        return _Kernel("h64_s4_out", 4, False)
    return _Kernel("h64_l_out" if splits == 1 else "h64_l", 4, splits > 1)


def _cache_supported(cache: torch.Tensor, device: torch.device) -> bool:
    return (
        cache.device == device
        and cache.dtype == torch.uint8
        and cache.dim() == 3
        and cache.shape[2] == _ROW_BYTES
        and cache.stride()[1:] == (_ROW_BYTES, 1)
        and cache.stride(0) < 1 << 24
        and cache.shape[0] <= 1 << 24
        and cache.shape[1].bit_count() == 1
    )


def mla_sparse_decode_supports(
    q: torch.Tensor,
    main_cache: torch.Tensor,
    extra_cache: torch.Tensor,
    num_splits: int,
) -> bool:
    return (
        q.is_cuda
        and get_gfx_from_device(q.device) == "gfx942"
        and torch.cuda.get_device_properties(q.device).multi_processor_count == _NUM_CU
        and q.dtype == torch.bfloat16
        and q.is_contiguous()
        and q.dim() == 3
        and q.shape[0] > 0
        and q.shape[1] in _HEADS
        and q.shape[2] == _HEAD_DIM
        and 1 <= num_splits <= _MAX_SPLITS
        and _cache_supported(main_cache, q.device)
        and _cache_supported(extra_cache, q.device)
    )


def _check_operands(q, caches, indices, indptrs, sink, positions, cos_sin, splits, out):
    ok = mla_sparse_decode_supports(q, *caches, splits)
    queries, heads = q.shape[:2] if ok else (0, 0)
    want = [(out, q.shape, q.dtype), (sink, (heads,), torch.float32)]
    want += [(positions, (queries,), torch.int64)]
    want += [(t, (t.numel(),), torch.int32) for t in indices]
    want += [(t, (queries + 1,), torch.int32) for t in indptrs]
    ok = ok and all(
        t.shape == shape and t.dtype == dtype and t.is_contiguous()
        for t, shape, dtype in want
    )
    ok = ok and cos_sin.shape[1:] == (64,) and cos_sin.dtype == torch.float32
    ok = ok and cos_sin.stride(1) == 1 and cos_sin.stride(0) < 1 << 31
    ok = ok and all(t.device == q.device for t in (cos_sin, *(w[0] for w in want)))
    if not ok:
        raise ValueError(
            "mla_sparse_decode: operand shape, dtype or layout not supported"
        )


def _launch(co: str, name: str, grid, threads: int, args, dev: int):
    launch_co(
        get_function(os.path.join(_DIR, co), f"mla_sparse_decode_{name}", dev),
        grid,
        (threads, 1, 1),
        args,
        stream=current_raw_stream(dev),
    )


def _decode(
    out: torch.Tensor,
    q: torch.Tensor,
    main_cache: torch.Tensor,
    main_indices: torch.Tensor,
    main_indptr: torch.Tensor,
    extra_cache: torch.Tensor,
    extra_indices: torch.Tensor,
    extra_indptr: torch.Tensor,
    attn_sink: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    scale: float,
    num_splits: int,
    fp32_weights: bool,
) -> None:
    _check_operands(
        q,
        (main_cache, extra_cache),
        (main_indices, extra_indices),
        (main_indptr, extra_indptr),
        attn_sink,
        positions,
        cos_sin,
        num_splits,
        out,
    )
    queries, heads = q.shape[0], q.shape[1]
    rows = main_indices.numel() + extra_indices.numel()
    fp32_weights = fp32_weights and heads > 16 and extra_indices.numel() > 0
    kernel = _select(
        heads, queries, num_splits, rows / (queries * num_splits), fp32_weights
    )
    blocks = (heads + 15) // 16

    def buf(*shape):
        return torch.empty(shape, dtype=torch.float32, device=q.device)

    def ptrs(*tensors):
        return [None if t is None else t.data_ptr() for t in tensors]

    part_acc = part_lse = None
    if kernel.reduce:
        part_acc = buf(queries * blocks, num_splits, 8192)
        part_lse = buf(queries * blocks, 16, num_splits, 2)
    elif kernel.name == "h64_s4_out":
        part_acc = buf((rows // 32 + 8 * queries) * (heads // 64), 1152)
    args = _MainArgs(
        *ptrs(main_indptr, extra_indptr, main_indices, extra_indices),
        *ptrs(q, main_cache, extra_cache, part_acc, part_lse),
        main_cache.stride(0),
        extra_cache.stride(0),
        main_cache.shape[0] * main_cache.shape[1],
        extra_cache.shape[0] * extra_cache.shape[1],
        main_cache.shape[1].bit_length() - 1,
        extra_cache.shape[1].bit_length() - 1,
        heads,
        num_splits | -(-(1 << 22) // num_splits) << 8,
        scale if heads <= 16 else scale * _LOG2_E,
        *ptrs(attn_sink, positions, cos_sin, out),
        cos_sin.stride(0),
    )
    split_groups = 1 if kernel.name == "h64_s4_out" else num_splits
    grid = (blocks // kernel.head_blocks, queries, split_groups)
    dev = q.device.index
    with device_guard(dev):
        co = "h32_fp32_weights.co" if fp32_weights else "h32.co"
        co = "h16.co" if heads <= 16 else co
        _launch(co, kernel.name, grid, 512, args, dev)
        if kernel.reduce:
            args = _ReduceArgs(
                *ptrs(part_lse, part_acc, attn_sink, out, positions, cos_sin),
                heads,
                cos_sin.stride(0),
            )
            grid = (8, blocks, queries)
            _launch("reduce.co", f"reduce_{num_splits}", grid, 256, args, dev)


_compiled_decode = register_asm_custom_op(
    "mla_sparse_decode", _decode, mutates_args=["out"]
)


def mla_sparse_decode(
    q: torch.Tensor,
    main_cache: torch.Tensor,
    main_indices: torch.Tensor,
    main_indptr: torch.Tensor,
    extra_cache: torch.Tensor,
    extra_indices: torch.Tensor,
    extra_indptr: torch.Tensor,
    attn_sink: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    scale: float,
    num_splits: int,
    out: torch.Tensor | None = None,
    fp32_weights: bool = False,
) -> torch.Tensor:
    """DeepSeek-V4 decode: FNUZ `main_cache`, OCP `extra_cache`, up to 2**18 rows."""
    out = torch.empty_like(q) if out is None else out
    decode = _compiled_decode if torch.compiler.is_compiling() else _decode
    decode(
        out,
        q,
        main_cache,
        main_indices,
        main_indptr,
        extra_cache,
        extra_indices,
        extra_indptr,
        attn_sink,
        positions,
        cos_sin,
        scale,
        num_splits,
        fp32_weights,
    )
    return out
