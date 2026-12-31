# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# gfx942 decode sort + fp8 per_1x128 quant; AITER_FUSED_SORT_QUANT_1X128=0 is a temporary rollback, to go after a release.

import ctypes
import functools
import os

import torch

from aiter import dtypes
from aiter.jit.core import AITER_ASM_DIR
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    launch_co,
    load_asm_cfg_csv,
)

_DIR = os.path.join(AITER_ASM_DIR, "gfx942", "fused_decode_sort_quant")
ENABLED = os.environ.get("AITER_FUSED_SORT_QUANT_1X128", "1") == "1"

_PTRS = (
    "topk_ids",
    "topk_weights",
    "expert_mask",
    "sorted_ids",
    "sorted_weights",
    "sorted_expert_ids",
    "num_valid_ids",
    "moe_buf",
    "x",
    "xq",
    "xs",
)
_INTS = (
    "tokens",
    "experts",
    "topk",
    "block_m",
    "moe_buf_vec",
    "zero_blocks",
    "groups",
    "var",
)


class _Args(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in _PTRS]
    _fields_ += [(n, ctypes.c_int) for n in _INTS]


@functools.cache
def _row():
    return load_asm_cfg_csv(os.path.join(_DIR, "fused_decode_sort_quant_1x128.csv"))[0]


def covers(num_experts, topk, model_dim, tokens=None):
    r = _row()
    return (
        model_dim == r["model_dim"]
        and 1 <= topk <= r["max_topk"]
        and 1 <= num_experts <= r["max_experts"]
        and (tokens is None or 1 <= tokens <= r["max_m"])
    )


@functools.cache
def limits():
    return _row()["max_m"], frozenset({_row()["model_dim"]})


def enabled():
    return ENABLED


def mask_ok(expert_mask):
    return expert_mask is None or (
        expert_mask.dtype == dtypes.i32 and expert_mask.is_contiguous()
    )


_ALL_EXPERTS: dict = {}


def _all_experts(num_experts, device):
    key = (num_experts, device)
    mask = _ALL_EXPERTS.get(key)
    if mask is None:
        mask = torch.ones(num_experts, dtype=dtypes.i32, device=device)
        if not torch.cuda.is_current_stream_capturing():
            _ALL_EXPERTS[key] = mask
    return mask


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
    dev = topk_ids.device
    shape = (M, hidden_states.shape[-1])
    if moe_buf.numel() == 0:
        moe_buf = torch.empty_like(hidden_states)
    if expert_mask is None:
        expert_mask = _all_experts(num_experts, dev)
    tensors = (
        topk_ids,
        topk_weights,
        expert_mask,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        num_valid_ids,
        moe_buf,
        hidden_states,
        a1,
        a1_scale,
    )
    if not (
        covers(num_experts, topk, shape[1], M)
        and block_size in (16, 32)
        and num_local_tokens is None
        and (topk_ids.dtype, topk_weights.dtype) == (dtypes.i32, dtypes.fp32)
        and topk_weights.shape == topk_ids.shape
        and mask_ok(expert_mask)
        and expert_mask.numel() == num_experts
        and hidden_states.dtype == dtypes.bf16
        and moe_buf.dtype in (dtypes.bf16, dtypes.fp16)
        and all(t.shape == shape for t in (hidden_states, moe_buf, a1))
        and all(t.is_cuda and t.device == dev and t.is_contiguous() for t in tensors)
        and hidden_states.data_ptr() % 8 == moe_buf.data_ptr() % 8 == 0
    ):
        raise ValueError("fused_decode_sort_quant_1x128: unsupported inputs")
    r = _row()
    nvec = M * shape[1] // 8
    zero_blocks = (nvec + 4095) // 4096
    groups = M * shape[1] // 128
    per_block = r["block_x"] // 32
    args = _Args(
        *[t.data_ptr() for t in tensors],
        M,
        num_experts,
        topk,
        block_size,
        nvec,
        zero_blocks,
        groups,
        0,
    )
    with device_guard(dev.index):
        launch_co(
            get_function(os.path.join(_DIR, r["co_name"]), r["knl_name"], dev.index),
            (1 + zero_blocks + (groups + per_block - 1) // per_block, 1, 1),
            (r["block_x"], 1, 1),
            args,
            stream=current_raw_stream(dev.index),
        )
