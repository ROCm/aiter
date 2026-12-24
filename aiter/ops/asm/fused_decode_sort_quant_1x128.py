# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx942 decode: moe_sorting(expert_mask) + moe_buf zero + get_quant(per_1x128) in one launch."""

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

_P = ctypes.c_void_p
_I = ctypes.c_int


class _Args(ctypes.Structure):
    _fields_ = [
        (n, _P)
        for n in (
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
    ] + [
        (n, _I)
        for n in (
            "tokens",
            "experts",
            "topk",
            "block_m",
            "moe_buf_vec",
            "zero_blocks",
            "groups",
            "var",
        )
    ]


@functools.cache
def _row():
    d = os.path.join(AITER_ASM_DIR, "gfx942", "fused_decode_sort_quant")
    r = load_asm_cfg_csv(os.path.join(d, "fused_decode_sort_quant_1x128.csv"))[0]
    return os.path.join(d, r["co_name"]), r


_ALL_EXPERTS: dict = {}


def all_experts_mask(experts, device):
    key = (experts, device)
    if key not in _ALL_EXPERTS and not torch.cuda.is_current_stream_capturing():
        _ALL_EXPERTS[key] = torch.ones(experts, dtype=dtypes.i32, device=device)
    return _ALL_EXPERTS.get(key)


def inputs_ok(
    hidden_states,
    topk_ids,
    topk_weights,
    model_dim,
    global_experts,
    block_m,
    expert_mask=None,
    num_local_tokens=None,
    compact_scale=False,
):
    r = _row()[1]
    if hidden_states.dim() != 2 or topk_ids.dim() != 2:
        return False
    tokens, topk = topk_ids.shape
    dev = hidden_states.device
    return (
        model_dim == int(r["model_dim"])
        and hidden_states.shape == (tokens, model_dim)
        and hidden_states.dtype == dtypes.bf16
        and 1 <= tokens <= int(r["max_m"])
        and 1 <= topk <= int(r["max_topk"])
        and 1 <= global_experts <= int(r["max_experts"])
        and block_m in (16, 32)
        and topk_ids.dtype == dtypes.i32
        and topk_weights.dtype == dtypes.fp32
        and topk_weights.shape == topk_ids.shape
        and all(
            t.is_cuda and t.device == dev and t.is_contiguous()
            for t in (hidden_states, topk_ids, topk_weights)
        )
        and (
            expert_mask is None
            or (
                expert_mask.dtype == dtypes.i32
                and expert_mask.numel() == global_experts
                and expert_mask.device == dev
                and expert_mask.is_contiguous()
            )
        )
        and num_local_tokens is None
        and not compact_scale
        and (
            expert_mask is not None or all_experts_mask(global_experts, dev) is not None
        )
    )


def fused_decode_sort_quant_1x128(
    hidden_states,
    topk_ids,
    topk_weights,
    *,
    model_dim,
    global_experts,
    block_m,
    moebuf_dtype,
    accumulate,
    compact_scale=False,
    num_local_tokens=None,
    expert_mask=None,
    dbg_flags=0,
):
    if not inputs_ok(
        hidden_states,
        topk_ids,
        topk_weights,
        model_dim,
        global_experts,
        block_m,
        expert_mask,
        num_local_tokens,
        compact_scale,
    ):
        raise ValueError("fused_decode_sort_quant_1x128: unsupported inputs")
    co, r = _row()
    device = hidden_states.device
    tokens, topk = topk_ids.shape
    max_sorted = topk_ids.numel() + global_experts * block_m - topk
    max_blocks = (max_sorted + block_m - 1) // block_m
    max_sorted = max_blocks * block_m
    sorted_ids = torch.empty(max_sorted, dtype=dtypes.i32, device=device)
    sorted_weights = torch.empty(max_sorted, dtype=dtypes.fp32, device=device)
    sorted_expert_ids = torch.empty(max_blocks, dtype=dtypes.i32, device=device)
    num_valid_ids = torch.empty(2, dtype=dtypes.i32, device=device)
    shape = (tokens, model_dim) if accumulate else (0, 0)
    moe_buf = torch.empty(shape, dtype=moebuf_dtype, device=device)
    a1 = torch.empty((tokens, model_dim), dtype=dtypes.fp8, device=device)
    a1_scale = torch.empty((tokens, model_dim // 128), dtype=dtypes.fp32, device=device)
    nvec = moe_buf.numel() * moe_buf.element_size() // 16
    zero_blocks = min(64, max(1, (nvec + 4095) // 4096))
    groups = tokens * model_dim // 128
    mask = (
        expert_mask
        if expert_mask is not None
        else all_experts_mask(global_experts, device)
    )
    args = _Args(
        topk_ids.data_ptr(),
        topk_weights.data_ptr(),
        mask.data_ptr(),
        sorted_ids.data_ptr(),
        sorted_weights.data_ptr(),
        sorted_expert_ids.data_ptr(),
        num_valid_ids.data_ptr(),
        moe_buf.data_ptr(),
        hidden_states.data_ptr(),
        a1.data_ptr(),
        a1_scale.data_ptr(),
        tokens,
        global_experts,
        topk,
        block_m,
        nvec,
        zero_blocks,
        groups,
        dbg_flags,
    )
    dev = device.index
    per_block = r["block_x"] // 32
    grid = 1 + zero_blocks + (groups + per_block - 1) // per_block
    with device_guard(dev):
        launch_co(
            get_function(co, r["knl_name"], dev),
            (grid, 1, 1),
            (r["block_x"], 1, 1),
            args,
            stream=current_raw_stream(dev),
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
