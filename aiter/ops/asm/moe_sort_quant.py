# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# gfx942 MoE sort + fp8 per_1x128 quant in one launch; AITER_MOE_FP8_SORT_QUANT=0 is a temporary rollback, to go after a release.

import ctypes
import functools
import glob
import os

import torch

from aiter import dtypes
from aiter.jit.core import AITER_ASM_DIR
from aiter.jit.utils.chip_info import get_cu_num
from aiter.ops.asm.asm_utils import (
    device_guard,
    get_function,
    launch_co,
    load_asm_cfg_csv,
)

_DIR = os.path.join(AITER_ASM_DIR, "gfx942", "moe_sort_quant")
ENABLED = os.environ.get("AITER_MOE_FP8_SORT_QUANT", "1") != "0"

_PTRS = (
    "topk_ids",
    "topk_weights",
    "hidden",
    "sorted_ids",
    "sorted_weights",
    "sorted_expert_ids",
    "num_valid_ids",
    "moe_buf",
    "a1",
    "a1_scale",
)


class MoeSortQuantArgs(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in _PTRS] + [
        (n, ctypes.c_int)
        for n in ("M", "block_size", "transpose_scale", "S", "reserved0", "reserved1")
    ]


@functools.cache
def _cfgs():
    tables = sorted(glob.glob(os.path.join(_DIR, "*.csv")))
    return tuple(row for table in tables for row in load_asm_cfg_csv(table))


@functools.cache
def rows():
    return {(c["E"], c["topk"], c["hidden"]): c for c in _cfgs()}


@functools.cache
def limits():
    return max(c["m_hi"] for c in _cfgs()), frozenset(c["hidden"] for c in _cfgs())


@functools.cache
def shapes():
    return frozenset((c["topk"], c["hidden"]) for c in _cfgs())


def covers(num_experts, topk, model_dim, tokens=None):
    c = rows().get((num_experts, topk, model_dim))
    return c is not None and (tokens is None or c["m_lo"] <= tokens <= c["m_hi"])


def mask_ok(expert_mask):
    return expert_mask is None


def enabled():
    return ENABLED and get_cu_num() == 304


def moe_sort_quant_fp8(
    hidden_states,
    topk_ids,
    topk_weights,
    sorted_ids,
    sorted_weights,
    sorted_expert_ids,
    num_valid_ids,
    moe_buf,
    a1,
    a1_scale,
    num_experts,
    block_size,
    num_local_tokens=None,
    expert_mask=None,
):
    M, topk = topk_ids.shape
    cfg = rows().get((num_experts, topk, hidden_states.shape[-1]))
    shape = (M, hidden_states.shape[-1])
    if moe_buf.numel() == 0:
        moe_buf = torch.empty_like(hidden_states)
    tensors = (
        topk_ids,
        topk_weights,
        hidden_states,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        moe_buf,
        a1,
        a1_scale,
    )
    dev = topk_ids.device
    if not (
        cfg is not None
        and cfg["m_lo"] <= M <= cfg["m_hi"]
        and block_size in (16, 32)
        and num_local_tokens is None
        and mask_ok(expert_mask)
        and (topk_ids.dtype, topk_weights.dtype) == (dtypes.i32, dtypes.fp32)
        and topk_weights.shape == topk_ids.shape
        and hidden_states.dtype == dtypes.bf16
        and moe_buf.dtype in (dtypes.bf16, dtypes.fp16)
        and all(t.shape == shape for t in (hidden_states, moe_buf, a1))
        and all(t.is_cuda and t.device == dev and t.is_contiguous() for t in tensors)
        and hidden_states.data_ptr() % 4 == moe_buf.data_ptr() % 4 == 0
    ):
        raise ValueError("moe_sort_quant_fp8: inputs do not match a kernel row")
    args = MoeSortQuantArgs(
        *[t.data_ptr() for t in tensors], M, block_size, 0, cfg["S"], 0, 0
    )
    with device_guard(dev.index):
        launch_co(
            get_function(os.path.join(_DIR, cfg["co_name"]), cfg["knl_name"]),
            (cfg["S"] + (M * (shape[1] // 128) + 3) // 4, 1, 1),
            (256, 1, 1),
            args,
        )
