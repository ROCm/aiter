# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# gfx942 prebuilt kernel for mla_reduce_v1 (16 heads x 512, one output row per tile).

import ctypes
import functools
import os
import re

import torch

from aiter.jit.core import AITER_ASM_DIR
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    get_gfx_from_device,
    launch_co,
    load_asm_cfg_csv,
)

_DIR = os.path.join(AITER_ASM_DIR, "gfx942", "mla_reduce_row")
_CSV = "mla_reduce_row.csv"
_THREADS, _SHARED_MEM, _MIN_KV_SPLITS = 256, 4136, 8
_MAX_TILES, _WIDE_MAX_TILES = 128, 2048


class MlaReduceRowArgs(ctypes.Structure):
    _fields_ = [
        ("p_partial_output", ctypes.c_void_p),
        ("p_reduce_indptr", ctypes.c_void_p),
        ("p_partial_lse", ctypes.c_void_p),
        ("p_reduce_partial_map", ctypes.c_void_p),
        ("p_final_output", ctypes.c_void_p),
        ("p_reduce_final_map", ctypes.c_void_p),
        ("num_reduce_tile", ctypes.c_int32),
        ("units_per_group", ctypes.c_int32),
        ("p_final_lse", ctypes.c_void_p),
        ("num_partial_rows", ctypes.c_int32),
        ("_pad", ctypes.c_int32),
    ]


assert ctypes.sizeof(MlaReduceRowArgs) == 72, ctypes.sizeof(MlaReduceRowArgs)


def _wide_env():
    v = os.environ.get("AITER_MLA_REDUCE_WIDE", "")
    m = re.match(r"\s*[+-]?\d+", v)
    return None if v == "" else (int(m.group()) if m else 0)


def _limits():
    wide = _wide_env()
    if os.environ.get("AITER_MLA_REDUCE_ROW", "1") == "0" or wide == 0:
        return 0, 0
    return (_WIDE_MAX_TILES, 0) if wide == 1 else (_MAX_TILES, _MIN_KV_SPLITS)


MAX_TILES, MIN_KV_SPLITS = _limits()


@functools.cache
def _table():
    return {
        (c["num_heads"], c["head_dim"]): c
        for c in load_asm_cfg_csv(os.path.join(_DIR, _CSV))
    }


@functools.cache
def _num_cu(dev):
    return torch.cuda.get_device_properties(dev).multi_processor_count


@functools.cache
def _is_gfx942(dev):
    return dev >= 0 and get_gfx_from_device(dev) == "gfx942"


def _is_flat(t, dtype):
    return t.dtype == dtype and t.is_contiguous()


def try_mla_reduce_row(
    partial_output,
    partial_lse,
    reduce_indptr,
    reduce_final_map,
    reduce_partial_map,
    max_seqlen_q,
    num_kv_splits,
    final_output,
    final_lse=None,
):
    dev = final_output.get_device()
    num_tiles = reduce_indptr.numel() - 1
    if not 1 <= num_tiles <= MAX_TILES or max_seqlen_q != 1 or not _is_gfx942(dev):
        return False
    if final_output.dim() != 3 or reduce_final_map is None:
        return False
    cfg = _table().get(tuple(final_output.shape[1:]))
    if cfg is None or num_tiles > cfg["max_tiles"]:
        return False
    num_cu = _num_cu(dev)
    if MIN_KV_SPLITS and (num_tiles > num_cu or 0 < num_kv_splits < MIN_KV_SPLITS):
        return False
    if (
        not _is_flat(final_output, torch.bfloat16)
        or not _is_flat(partial_output, torch.float32)
        or not _is_flat(partial_lse, torch.float32)
        or not _is_flat(reduce_indptr, torch.int32)
        or not _is_flat(reduce_final_map, torch.int32)
        or not _is_flat(reduce_partial_map, torch.int32)
        or (final_lse is not None and not _is_flat(final_lse, torch.float32))
    ):
        return False
    heads, dv = final_output.shape[1:]
    num_partial_rows = partial_output.numel() // (heads * dv)
    if (
        partial_output.shape[-2:] != (heads, dv)
        or partial_lse.numel() < num_partial_rows * heads
        or partial_output.nbytes >= 1 << 32
    ):
        return False

    units, per_group = num_tiles * heads * dv // 256, cfg["units_per_group"]
    grid = max(min(units, num_cu * 4), -(-units // per_group))
    args = MlaReduceRowArgs()
    args.p_partial_output = partial_output.data_ptr()
    args.p_reduce_indptr = reduce_indptr.data_ptr()
    args.p_partial_lse = partial_lse.data_ptr()
    args.p_reduce_partial_map = reduce_partial_map.data_ptr()
    args.p_final_output = final_output.data_ptr()
    args.p_reduce_final_map = reduce_final_map.data_ptr()
    args.num_reduce_tile = num_tiles
    args.units_per_group = per_group
    args.p_final_lse = 0 if final_lse is None else final_lse.data_ptr()
    args.num_partial_rows = num_partial_rows
    co_path = os.path.join(_DIR, cfg["co_name"])
    with device_guard(dev):
        launch_co(
            get_function(co_path, cfg["knl_name"], dev),
            (grid, 1, 1),
            (_THREADS, 1, 1),
            args,
            stream=current_raw_stream(dev),
            shared_mem=_SHARED_MEM,
        )
    return True
