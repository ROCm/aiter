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
    device_guard,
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


def _enabled():
    return os.environ.get("AITER_MLA_DECODE_PS16", "1") != "0"


@functools.cache
def _table(arch):
    return {
        (c["heads"], c["qk_dim"], c["v_dim"]): c
        for c in load_asm_cfg_csv(os.path.join(AITER_ASM_DIR, arch, _SUBDIR, _CSV))
    }


def _i32(t):
    return t is not None and t.dtype == torch.int32 and t.is_contiguous()


def try_mla_decode_ps16(
    q,
    kv_buffer,
    kv_indices,
    work_indptr,
    work_info_set,
    page_size,
    nhead_kv,
    softmax_scale,
    split_o,
    split_lse,
    output,
    kv_scale,
    g_kv_indptr,
    cp_world_size,
):
    if page_size != 1 or nhead_kv != 1 or g_kv_indptr is not None:
        return False
    if not q.is_cuda or not _enabled():
        return False
    if cp_world_size != 1 or q.dim() != 3 or output.dim() != 3:
        return False
    if (
        q.dtype != torch.bfloat16
        or not q.is_contiguous()
        or not kv_buffer.is_contiguous()
        or output.dtype != torch.bfloat16
        or not output.is_contiguous()
        or split_o.dtype != torch.float32
        or not split_o.is_contiguous()
        or split_lse.dtype != torch.float32
        or not split_lse.is_contiguous()
        or not (_i32(kv_indices) and _i32(work_indptr) and _i32(work_info_set))
    ):
        return False
    rows, heads, qk_dim = q.shape
    v_dim = output.shape[2]
    if kv_buffer.shape[-1] != qk_dim or output.shape[:2] != (rows, heads):
        return False
    if kv_buffer.numel() != kv_buffer.shape[0] * qk_dim:
        return False
    if split_o.shape[-2:] != (heads, v_dim) or split_lse.shape[-2:] != (heads, 1):
        return False
    if kv_scale is not None and (
        kv_scale.dtype != torch.float32
        or kv_scale.numel() != 1
        or kv_scale.device != q.device
    ):
        return False
    if any(
        t.device != q.device
        for t in (kv_buffer, kv_indices, work_indptr, work_info_set, output)
    ):
        return False
    dev = q.device.index
    arch = get_gfx_from_device(dev)
    if arch != "gfx942":
        return False
    cfg = _table(arch).get((heads, qk_dim, v_dim))
    if cfg is None:
        return False

    args = MlaDecodePs16Args()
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
    co_path = os.path.join(AITER_ASM_DIR, arch, _SUBDIR, cfg["co_name"])
    with device_guard(dev):
        func = get_function(co_path, cfg["knl_name"], dev)
        launch_co(
            func,
            (work_indptr.numel() - 1, 1, 1),
            (_THREADS, 1, 1),
            args,
            stream=current_raw_stream(dev),
        )
    return True
