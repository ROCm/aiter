# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# gfx942 prebuilt kernel for mla_reduce_v1 (16 heads x 512, more reduce tiles than CUs).

import ctypes
import functools
import os
import re
import sys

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

_DIR = os.path.join(AITER_ASM_DIR, "gfx942", "mla_reduce_ps16")
_CSV = "mla_reduce_ps16.csv"
_HEADS, _DV, _WAVE, _THREADS = 16, 512, 64, 128


class MlaReducePs16Args(ctypes.Structure):
    _fields_ = [
        ("p_reduce_indptr", ctypes.c_void_p),
        ("p_reduce_final_map", ctypes.c_void_p),
        ("p_reduce_partial_map", ctypes.c_void_p),
        ("p_final_lse", ctypes.c_void_p),
        ("p_final_output", ctypes.c_void_p),
        ("p_partial_lse", ctypes.c_void_p),
        ("p_partial_output", ctypes.c_void_p),
        ("stride_s_o", ctypes.c_int32),
        ("stride_h_o", ctypes.c_int32),
        ("max_splits", ctypes.c_int32),
        ("num_reduce_tile", ctypes.c_int32),
        ("max_seqlen_q", ctypes.c_int32),
        ("num_kv_splits", ctypes.c_int32),
        ("output_lse", ctypes.c_bool),
        ("use_reduce_final_map", ctypes.c_bool),
        ("_pad", ctypes.c_uint8 * 6),
        ("lds_scale_cap", ctypes.c_int32),
        ("num_workgroups", ctypes.c_int32),
    ]


assert ctypes.sizeof(MlaReducePs16Args) == 96, ctypes.sizeof(MlaReducePs16Args)


_MAX_CU, _WIDE_MAX_TILES = 304, 2048


def _wide_forced():
    m = re.match(r"\s*[+-]?\d+", os.environ.get("AITER_MLA_REDUCE_WIDE", ""))
    return m is not None and int(m.group()) == 1


@functools.cache
def _table():
    rows = {}
    for cfg in load_asm_cfg_csv(os.path.join(_DIR, _CSV)):
        for r in range(cfg["rows_lo"], cfg["rows_hi"] + 1):
            rows[r] = cfg
    return rows


@functools.cache
def _num_cu(dev):
    return torch.cuda.get_device_properties(dev).multi_processor_count


@functools.cache
def _is_gfx942(dev):
    return dev >= 0 and get_gfx_from_device(dev) == "gfx942"


def _min_tiles():
    if os.environ.get("AITER_MLA_REDUCE_PS16", "1") == "0":
        return sys.maxsize
    return max(_MAX_CU, _WIDE_MAX_TILES if _wide_forced() else 0) + 1


MIN_TILES = _min_tiles()


def try_mla_reduce_ps16(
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
    if num_tiles < MIN_TILES or max_seqlen_q != 1 or not _is_gfx942(dev):
        return False
    if final_output.dim() != 3 or final_output.dtype != torch.bfloat16:
        return False
    rows, heads, dv = final_output.shape
    if heads != _HEADS or dv != _DV or final_output.stride(2) != 1:
        return False
    if (
        partial_output.dtype != torch.float32
        or not partial_output.is_contiguous()
        or partial_output.shape[-2:] != (_HEADS, _DV)
        or partial_lse.dtype != torch.float32
        or not partial_lse.is_contiguous()
        or reduce_indptr.dtype != torch.int32
        or not reduce_indptr.is_contiguous()
        or reduce_partial_map.dtype != torch.int32
        or not reduce_partial_map.is_contiguous()
    ):
        return False
    if final_lse is not None and (
        final_lse.dtype != torch.float32 or not final_lse.is_contiguous()
    ):
        return False
    if reduce_final_map is not None and (
        reduce_final_map.dtype != torch.int32 or not reduce_final_map.is_contiguous()
    ):
        return False
    cfg = _table().get(rows)
    if cfg is None:
        return False

    max_splits = max(_num_cu(dev), int(num_kv_splits))
    cap = (
        _WAVE
        if max_splits <= _WAVE
        else (4 * _WAVE if max_splits <= 4 * _WAVE else -(-max_splits // _WAVE) * _WAVE)
    )
    lds = max_splits * 4 + cap * 4 + max(cap - 4 * _WAVE, 0) * 4
    grid = _HEADS * cfg["chunks"] * rows
    args = MlaReducePs16Args()
    args.p_reduce_indptr = reduce_indptr.data_ptr()
    args.p_reduce_final_map = (
        0 if reduce_final_map is None else reduce_final_map.data_ptr()
    )
    args.p_reduce_partial_map = reduce_partial_map.data_ptr()
    args.p_final_lse = 0 if final_lse is None else final_lse.data_ptr()
    args.p_final_output = final_output.data_ptr()
    args.p_partial_lse = partial_lse.data_ptr()
    args.p_partial_output = partial_output.data_ptr()
    args.stride_s_o = final_output.stride(0)
    args.stride_h_o = final_output.stride(1)
    args.max_splits = max_splits
    args.num_reduce_tile = num_tiles
    args.max_seqlen_q = max_seqlen_q
    args.num_kv_splits = int(num_kv_splits)
    args.output_lse = final_lse is not None
    args.use_reduce_final_map = reduce_final_map is not None
    args.lds_scale_cap = cap
    args.num_workgroups = grid
    co_path = os.path.join(_DIR, cfg["co_name"])
    with device_guard(dev):
        launch_co(
            get_function(co_path, cfg["knl_name"], dev),
            (grid, 1, 1),
            (_THREADS, 1, 1),
            args,
            stream=current_raw_stream(dev),
            shared_mem=lds,
        )
    return True
