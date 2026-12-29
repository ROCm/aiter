# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""GQA decode, one token per sequence, FP8 FNUZ cache. paged_attn_decode_long is not bit-identical to paged_attn_decode."""

import ctypes
import functools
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
)

_DIR = os.path.join(AITER_ASM_DIR, "gfx942", "paged_attn_decode")
_NUM_CU = 304
_HEAD_DIM = 128
_BLOCK_SIZE = 16
_PARTITION_SIZE = 256
_QUERIES_PER_KV = (8, 16)
_REDUCE_PARTITIONS = (24, 64, 128, 512, 1024)
_GROUPS_PER_SLOT = 2
_LONG_REDUCE_PARTITIONS = (8, 32, 128, 512)
_LONG_HEADS = (64, 4)
_LONG_MAX_SEQ_LEN = 131073


class _Long(NamedTuple):
    groups: int
    default_up_to: int


_LONG = {
    1: _Long(912, 65536),
    4: _Long(912, 131072),
    16: _Long(1824, 65536),
    64: _Long(1824, 16384),
}


class _MainArgs(ctypes.Structure):
    _fields_: ClassVar = [
        ("q", ctypes.c_void_p),
        ("key_cache", ctypes.c_void_p),
        ("value_cache", ctypes.c_void_p),
        ("block_table", ctypes.c_void_p),
        ("seq_lens", ctypes.c_void_p),
        ("part_out", ctypes.c_void_p),
        ("part_sum", ctypes.c_void_p),
        ("part_max", ctypes.c_void_p),
        ("k_scale", ctypes.c_void_p),
        ("v_scale", ctypes.c_void_p),
        ("block_stride", ctypes.c_int64),
        ("head_stride", ctypes.c_int64),
        ("num_seqs", ctypes.c_int32),
        ("num_kv_heads", ctypes.c_int32),
        ("table_stride", ctypes.c_int32),
        ("partitions", ctypes.c_int32),
        ("scale", ctypes.c_float),
        ("splits_inv", ctypes.c_uint32),
        ("query_stride", ctypes.c_int64),
    ]


assert ctypes.sizeof(_MainArgs) == 128


class _ReduceArgs(ctypes.Structure):
    _fields_: ClassVar = [
        ("part_sum", ctypes.c_void_p),
        ("part_max", ctypes.c_void_p),
        ("part_out", ctypes.c_void_p),
        ("out", ctypes.c_void_p),
        ("seq_lens", ctypes.c_void_p),
        ("num_heads", ctypes.c_int32),
        ("partitions", ctypes.c_int32),
    ]


assert ctypes.sizeof(_ReduceArgs) == 48


def _layout(t: torch.Tensor) -> tuple:
    return t.shape, t.stride(), t.dtype, t.device


def _dense(layout: tuple, shape: tuple, dtype: torch.dtype, device) -> bool:
    size, stride = layout[:2]
    step = 1
    for n, s in zip(reversed(size), reversed(stride)):
        if n != 1 and s != step:
            return False
        step *= n
    return size == shape and layout[2] == dtype and layout[3] == device


def _cache_supported(layout: tuple, shape: tuple, stride: tuple, device) -> bool:
    return (
        layout[0][2:] == shape
        and layout[1][2:] == stride
        and layout[2] in (torch.uint8, torch.float8_e4m3fnuz)
        and layout[3] == device
        and 0 not in layout[0]
        and layout[1][0] < 1 << 32
    )


@functools.lru_cache(maxsize=256)
def _layouts_supported(q, key_cache, value_cache, block_table, seq_lens, *scales):
    shape, device = q[0], q[3]
    if len(shape) != 3 or len(block_table[0]) != 2 or device.type != "cuda":
        return False
    seqs, heads = shape[:2]
    return (
        get_gfx_from_device(device) == "gfx942"
        and torch.cuda.get_device_properties(device).multi_processor_count == _NUM_CU
        and seqs > 0
        and q[0][2] == _HEAD_DIM
        and q[1][1:] == (_HEAD_DIM, 1)
        and q[2] == torch.bfloat16
        and _cache_supported(key_cache, (8, 16, 16), (256, 16, 1), device)
        and _cache_supported(value_cache, (128, 16), (16, 1), device)
        and key_cache[0][:2] == value_cache[0][:2]
        and key_cache[1][:2] == value_cache[1][:2]
        and heads % key_cache[0][1] == 0
        and heads // key_cache[0][1] in _QUERIES_PER_KV
        and _dense(block_table, (seqs, block_table[0][1]), torch.int32, device)
        and _dense(seq_lens, (seqs,), torch.int32, device)
        and all(
            s[0].numel() == 1 and s[2] == torch.float32 and s[3] == device
            for s in scales
        )
    )


def paged_attn_decode_supports(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> bool:
    tensors = (q, key_cache, value_cache, block_table, seq_lens, k_scale, v_scale)
    return (
        _layouts_supported(*map(_layout, tensors))
        # The kernels read each row in groups of 4 blocks.
        and 1 <= max_seq_len <= block_table.shape[1] // 4 * 4 * _BLOCK_SIZE
        and max_seq_len <= _REDUCE_PARTITIONS[-1] * _PARTITION_SIZE
    )


def _launch(co: str, name: str, grid, threads: int, args, dev: int):
    launch_co(
        get_function(os.path.join(_DIR, co), f"pa_decode_{name}", dev),
        grid,
        (threads, 1, 1),
        args,
        stream=current_raw_stream(dev),
    )


def paged_attn_decode(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    scale: float,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    out = torch.empty_like(q) if out is None else out
    if not (
        paged_attn_decode_supports(
            q,
            key_cache,
            value_cache,
            block_table,
            seq_lens,
            max_seq_len,
            k_scale,
            v_scale,
        )
        and _dense(_layout(out), q.shape, q.dtype, q.device)
    ):
        raise ValueError(
            "paged_attn_decode: operand shape, dtype or layout not supported"
        )
    seqs, heads = q.shape[:2]
    kv_heads = key_cache.shape[1]
    partitions = -(-max_seq_len // _PARTITION_SIZE)
    count = seqs * heads * partitions
    scratch = q.new_empty(count * (_HEAD_DIM + 4))
    part_out = scratch.data_ptr()
    part_sum = part_out + count * _HEAD_DIM * 2
    part_max = part_sum + count * 4
    slots = _GROUPS_PER_SLOT * 3 * _NUM_CU
    splits = min(partitions, -(-slots // (seqs * kv_heads)))

    def ptrs(*tensors):
        return [t.data_ptr() for t in tensors]

    main = _MainArgs(
        *ptrs(q, key_cache, value_cache, block_table, seq_lens),
        part_out,
        part_sum,
        part_max,
        *ptrs(k_scale, v_scale),
        key_cache.stride(0),
        key_cache.stride(1),
        seqs,
        kv_heads,
        block_table.shape[1],
        partitions,
        scale,
        -(-(1 << 21) // splits),
        q.stride(0),
    )
    reduce = _ReduceArgs(
        part_sum, part_max, part_out, *ptrs(out, seq_lens), heads, partitions
    )
    size = next(n for n in _REDUCE_PARTITIONS if partitions <= n)
    ratio = heads // kv_heads
    dev = q.device.index
    with device_guard(dev):
        grid = (kv_heads, seqs, splits)
        _launch(f"g{ratio}.co", f"g{ratio}", grid, 256, main, dev)
        _launch("reduce.co", f"reduce_{size}", (2 * heads, seqs, 1), 64, reduce, dev)
    return out


def paged_attn_decode_long_supports(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
) -> bool:
    if q.dim() != 3 or (q.shape[1], key_cache.shape[1]) != _LONG_HEADS:
        return False
    seqs = q.shape[0]
    if (
        seqs not in _LONG
        or max_seq_len <= _LONG[seqs].default_up_to
        or max_seq_len > _LONG_MAX_SEQ_LEN
    ):
        return False
    return paged_attn_decode_supports(
        q,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        max_seq_len,
        k_scale,
        v_scale,
    )


def paged_attn_decode_long(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    scale: float,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    out = torch.empty_like(q) if out is None else out
    if not (
        paged_attn_decode_long_supports(
            q,
            key_cache,
            value_cache,
            block_table,
            seq_lens,
            max_seq_len,
            k_scale,
            v_scale,
        )
        and _dense(_layout(out), q.shape, q.dtype, q.device)
    ):
        raise ValueError(
            "paged_attn_decode_long: operand shape, dtype or layout not supported"
        )
    seqs, heads = q.shape[:2]
    kv_heads = key_cache.shape[1]
    dev = q.device.index
    partitions = -(-max_seq_len // _PARTITION_SIZE)
    splits = min(partitions, -(-_LONG[seqs].groups // (seqs * kv_heads)))
    count = seqs * heads * splits
    scratch = torch.empty(count * (_HEAD_DIM + 2), dtype=torch.float32, device=q.device)
    part_out = scratch.data_ptr()
    part_sum = part_out + count * _HEAD_DIM * 4
    part_max = part_sum + count * 4
    main = _MainArgs(
        *(t.data_ptr() for t in (q, key_cache, value_cache, block_table, seq_lens)),
        part_out,
        part_sum,
        part_max,
        k_scale.data_ptr(),
        v_scale.data_ptr(),
        key_cache.stride(0),
        key_cache.stride(1),
        seqs,
        kv_heads,
        block_table.shape[1],
        splits,
        scale,
        -(-(1 << 21) // splits),
        q.stride(0),
    )

    def _launch_long(co, name, grid, threads, args):
        launch_co(
            get_function(os.path.join(_DIR, co), name, dev),
            grid,
            (threads, 1, 1),
            args,
            stream=current_raw_stream(dev),
        )

    with device_guard(dev):
        _launch_long("long.co", "gql_main", (kv_heads, seqs, splits), 256, main)
        size = next(n for n in _LONG_REDUCE_PARTITIONS if splits <= n)
        reduce = _ReduceArgs(
            part_sum,
            part_max,
            part_out,
            out.data_ptr(),
            seq_lens.data_ptr(),
            heads,
            splits,
        )
        _launch_long(
            "long_reduce.co", f"gql_red{size}", (2 * heads, seqs, 1), 64, reduce
        )
    return out
