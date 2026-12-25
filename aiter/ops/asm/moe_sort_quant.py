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
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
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
def _shapes():
    if get_gfx_runtime() != "gfx942" or get_cu_num() != 304:
        return frozenset()
    return frozenset(
        (c["E"], m) for c in _cfgs() for m in range(c["m_lo"], c["m_hi"] + 1)
    )


def has_row(num_experts, num_tokens):
    return ENABLED and (num_experts, num_tokens) in _shapes()


def _row_ok(cfg, topk_ids, topk_weights, hidden_states, block_size, output=None):
    M, topk = topk_ids.shape
    dev = topk_ids.device
    shape = (M, cfg["hidden"])
    return (
        cfg["m_lo"] <= M <= cfg["m_hi"]
        and topk == cfg["topk"]
        and (topk_ids.dtype, topk_weights.dtype, hidden_states.dtype)
        == (dtypes.i32, dtypes.fp32, dtypes.bf16)
        and all(
            t.is_cuda and t.device == dev and t.is_contiguous()
            for t in (topk_ids, topk_weights, hidden_states)
        )
        and topk_weights.shape == topk_ids.shape
        and hidden_states.shape == shape
        and block_size in (16, 32)
        and hidden_states.data_ptr() % 4 == 0
        and (
            output is None
            or (
                output.dtype == dtypes.bf16
                and output.device == dev
                and output.shape == shape
                and output.is_contiguous()
                and output.data_ptr() % 4 == 0
            )
        )
    )


def find_cfg(
    num_experts, topk_ids, topk_weights, hidden_states, block_size, output=None
):
    for cfg in _cfgs():
        if cfg["E"] == num_experts and _row_ok(
            cfg, topk_ids, topk_weights, hidden_states, block_size, output
        ):
            return cfg
    return None


def moe_sort_quant_fp8(
    cfg,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    hidden_states: torch.Tensor,
    block_size: int,
    output: torch.Tensor | None = None,
):
    M, topk = topk_ids.shape
    E, model_dim = cfg["E"], cfg["hidden"]
    dev = topk_ids.device
    if not _row_ok(cfg, topk_ids, topk_weights, hidden_states, block_size, output):
        raise ValueError("moe_sort_quant_fp8: inputs do not match the kernel row")
    max_num_m_blocks = (M * topk + E * block_size - topk + block_size - 1) // block_size
    sorted_ids = torch.empty(
        max_num_m_blocks * block_size, dtype=dtypes.i32, device=dev
    )
    sorted_weights = torch.empty(
        max_num_m_blocks * block_size, dtype=dtypes.fp32, device=dev
    )
    sorted_expert_ids = torch.empty(max_num_m_blocks, dtype=dtypes.i32, device=dev)
    num_valid_ids = torch.empty(2, dtype=dtypes.i32, device=dev)
    moe_buf = (
        output
        if output is not None
        else torch.empty((M, model_dim), dtype=dtypes.bf16, device=dev)
    )
    a1 = torch.empty((M, model_dim), dtype=dtypes.fp8, device=dev)
    a1_scale = torch.empty((M, model_dim // 128), dtype=dtypes.fp32, device=dev)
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
    args = MoeSortQuantArgs(
        *[t.data_ptr() for t in tensors],
        M,
        block_size,
        0,
        cfg["S"],
        0,
        0,
    )
    with device_guard(dev.index):
        func = get_function(
            os.path.join(_DIR, cfg["co_name"]),
            cfg["knl_name"],
        )
        launch_co(
            func,
            (cfg["S"] + (M * (model_dim // 128) + 3) // 4, 1, 1),
            (256, 1, 1),
            args,
        )
    return (
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        moe_buf,
        a1,
        a1_scale,
    )
