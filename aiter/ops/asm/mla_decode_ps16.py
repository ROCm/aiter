# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# gfx942 prebuilt kernel for persistent bf16 MLA decode stage 1 (16 heads, 576 / 512, one query per request, page 1).

import ctypes
import functools
import os

import torch

from aiter.jit.core import AITER_ASM_DIR
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    get_function,
    get_gfx_from_device,
    launch_co,
    load_asm_cfg_csv,
)

_SUBDIR = "mla_decode_ps16"
_CSV = "mla_decode_ps16.csv"
_THREADS = 256


class MlaDecodePs16Args(ctypes.Structure):
    _fields_ = [
        ("p_kv", ctypes.c_void_p),
        ("p_kv_indices", ctypes.c_void_p),
        ("p_q", ctypes.c_void_p),
        ("p_work_indptr", ctypes.c_void_p),
        ("p_work_info", ctypes.c_void_p),
        ("p_split_o", ctypes.c_void_p),
        ("p_split_lse", ctypes.c_void_p),
        ("softmax_scale", ctypes.c_float),
        ("p_kv_scale", ctypes.c_void_p),
        ("p_output", ctypes.c_void_p),
    ]


assert ctypes.sizeof(MlaDecodePs16Args) == 80, ctypes.sizeof(MlaDecodePs16Args)


class MlaDecodePs16ReduceArgs(ctypes.Structure):
    _fields_ = MlaDecodePs16Args._fields_ + [
        ("p_reduce_indptr", ctypes.c_void_p),
        ("p_reduce_partial_map", ctypes.c_void_p),
        ("p_counters", ctypes.c_void_p),
        ("p_final_lse", ctypes.c_void_p),
    ]


assert ctypes.sizeof(MlaDecodePs16ReduceArgs) == 112, ctypes.sizeof(
    MlaDecodePs16ReduceArgs
)


_counters = {}


def _enabled():
    return os.environ.get("AITER_MLA_DECODE_PS16", "1") != "0"


@functools.cache
def _table(arch):
    return {
        (c["heads"], c["qk_dim"], c["v_dim"], c["batch"], c["wide"]): c
        for c in load_asm_cfg_csv(os.path.join(AITER_ASM_DIR, arch, _SUBDIR, _CSV))
    }


@functools.cache
def _reduce_wide_env():
    v = os.environ.get("AITER_MLA_REDUCE_WIDE", "")
    try:
        return int(v) if v else -1
    except ValueError:
        return 0


@functools.cache
def _num_cu(dev):
    return torch.cuda.get_device_properties(dev).multi_processor_count


def _reduce_takes_wide(num_reduce_tile, num_kv_splits, dev):
    env = _reduce_wide_env()
    if env == 0 or num_reduce_tile > 2048:
        return False
    many_splits = num_kv_splits <= 0 or num_kv_splits >= 8
    return env == 1 or (num_reduce_tile <= _num_cu(dev) and many_splits)


def _i32(t):
    return t is not None and t.dtype == torch.int32 and t.is_contiguous()


def try_mla_decode_ps16(
    q,
    kv_buffer,
    kv_indices,
    work_indptr,
    work_info_set,
    max_seqlen_q,
    page_size,
    nhead_kv,
    softmax_scale,
    split_o,
    split_lse,
    output,
    final_lse,
    kv_scale,
    g_kv_indptr,
    cp_world_size,
    reduce_indptr=None,
    reduce_partial_map=None,
    num_kv_splits=0,
):
    if not _enabled() or not q.is_cuda or max_seqlen_q != 1 or page_size != 1:
        return 0
    if nhead_kv != 1 or final_lse is not None or g_kv_indptr is not None:
        return 0
    if cp_world_size != 1 or q.dim() != 3 or output.dim() != 3:
        return 0
    if (
        q.dtype != torch.bfloat16
        or not q.is_contiguous()
        or kv_buffer.dtype != torch.bfloat16
        or not kv_buffer.is_contiguous()
        or output.dtype != torch.bfloat16
        or not output.is_contiguous()
        or split_o.dtype != torch.float32
        or not split_o.is_contiguous()
        or split_lse.dtype != torch.float32
        or not split_lse.is_contiguous()
        or not (_i32(kv_indices) and _i32(work_indptr) and _i32(work_info_set))
    ):
        return 0
    rows, heads, qk_dim = q.shape
    v_dim = output.shape[2]
    if kv_buffer.shape[-1] != qk_dim or output.shape[:2] != (rows, heads):
        return 0
    if split_o.shape[-2:] != (heads, v_dim) or split_lse.shape[-2:] != (heads, 1):
        return 0
    if kv_scale is not None and kv_scale.dtype != torch.float32:
        return 0
    dev = q.device.index
    arch = get_gfx_from_device(dev)
    if arch != "gfx942":
        return 0
    table = _table(arch)
    cfg = table.get((heads, qk_dim, v_dim, 0, 0))
    if cfg is None:
        return 0
    fused = None
    if _i32(reduce_indptr) and _i32(reduce_partial_map):
        num_reduce_tile = reduce_indptr.numel() - 1
        wide = _reduce_takes_wide(num_reduce_tile, num_kv_splits, dev)
        fused = table.get((heads, qk_dim, v_dim, rows, int(wide)))
    ck = (dev, torch.cuda.current_stream(q.device).cuda_stream)
    if fused is not None:
        if ck not in _counters and not torch.cuda.is_current_stream_capturing():
            _counters[ck] = torch.zeros(16384, dtype=torch.int32, device=q.device)
        if ck in _counters:
            cfg = fused

    args = MlaDecodePs16Args() if cfg is not fused else MlaDecodePs16ReduceArgs()
    args.p_kv = kv_buffer.data_ptr()
    args.p_kv_indices = kv_indices.data_ptr()
    args.p_q = q.data_ptr()
    args.p_work_indptr = work_indptr.data_ptr()
    args.p_work_info = work_info_set.data_ptr()
    args.p_split_o = split_o.data_ptr()
    args.p_split_lse = split_lse.data_ptr()
    args.softmax_scale = softmax_scale
    args.p_kv_scale = 0 if kv_scale is None else kv_scale.data_ptr()
    args.p_output = output.data_ptr()
    if cfg is fused:
        args.p_reduce_indptr = reduce_indptr.data_ptr()
        args.p_reduce_partial_map = reduce_partial_map.data_ptr()
        args.p_counters = _counters[ck].data_ptr()
        args.p_final_lse = 0
    co_path = os.path.join(AITER_ASM_DIR, arch, _SUBDIR, cfg["co_name"])
    func = get_function(co_path, cfg["knl_name"], dev)
    launch_co(
        func,
        (work_indptr.numel() - 1, 1, 1),
        (_THREADS, 1, 1),
        args,
        stream=current_raw_stream(dev),
    )
    return 2 if cfg is fused else 1
