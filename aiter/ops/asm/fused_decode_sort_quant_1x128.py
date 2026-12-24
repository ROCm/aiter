# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx942 decode: moe_sorting(expert_mask) + moe_buf zero + get_quant(per_1x128) in one launch.

`fused_moe` asks `fused_decode_sort_quant_1x128_ok` and then calls
`fused_decode_sort_quant_1x128`. Routing follows moe_sorting: an id outside
[0, global_experts) routes nowhere, and a token that names one expert twice keeps one
route.
"""

import ctypes
import functools
import os

import torch

from aiter import ActivationType, dtypes
from aiter.jit.core import AITER_ASM_DIR
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.asm.asm_utils import (
    current_raw_stream,
    device_guard,
    get_function,
    launch_co,
    load_asm_cfg_csv,
)

# Temporary rollback switch, to be removed once the kernel has shipped in a release:
# AITER_FUSED_SORT_QUANT_1X128=0 sends its calls back to moe_sorting + get_quant.
_ENABLED = os.environ.get("AITER_FUSED_SORT_QUANT_1X128", "1") == "1"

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
    global_experts,
    block_m,
    expert_mask=None,
):
    """The tensors against the kernel's table row."""
    r = _row()[1]
    if hidden_states.dim() != 2 or topk_ids.dim() != 2:
        return False
    tokens, topk = topk_ids.shape
    dev = hidden_states.device
    return (
        1 <= tokens <= r["max_m"]
        and hidden_states.shape == (tokens, r["model_dim"])
        and hidden_states.dtype == dtypes.bf16
        and 1 <= topk <= r["max_topk"]
        and 1 <= global_experts <= r["max_experts"]
        and block_m in (16, 32)
        and topk_ids.dtype == dtypes.i32
        and topk_weights.dtype == dtypes.fp32
        and topk_weights.shape == topk_ids.shape
        and all(
            t.is_cuda and t.device == dev and t.is_contiguous()
            for t in (hidden_states, topk_ids, topk_weights)
        )
        # the kernel loads the activations 8 bytes at a time
        and hidden_states.data_ptr() % 8 == 0
        and (
            all_experts_mask(global_experts, dev) is not None
            if expert_mask is None
            else expert_mask.dtype == dtypes.i32
            and expert_mask.numel() == global_experts
            and expert_mask.device == dev
            and expert_mask.is_contiguous()
        )
    )


def fused_decode_sort_quant_1x128_ok(
    hidden_states,
    topk_ids,
    topk_weights,
    *,
    global_experts,
    block_m,
    expert_mask,
    num_local_tokens,
    q_dtype_a,
    q_dtype_w,
    activation,
    is_g1u1,
    has_a1_scale,
    need_local_topk_ids,
    run_1stage,
    stage1_is_ck,
    hidden_pad,
    ksplit,
):
    """Whether the kernel replaces the sort and the quant of a per_1x128 fused_moe call.
    The rest of the plan is what stage 1 needs: CK 2-stage, which reads row-major scales,
    and no split-K, which reads the bf16 activations. A caller's a1_scale stays with the
    generic quant."""
    if not _ENABLED or num_local_tokens is not None or has_a1_scale:
        return False
    try:
        if get_gfx_runtime() != "gfx942":
            return False
    except (KeyError, OSError, RuntimeError):
        return False
    return (
        q_dtype_a == dtypes.fp8
        and q_dtype_w == dtypes.fp8
        and activation == ActivationType.Silu
        and is_g1u1
        and not need_local_topk_ids
        and not run_1stage
        and stage1_is_ck
        and hidden_pad == 0
        and ksplit <= 1
        and inputs_ok(
            hidden_states, topk_ids, topk_weights, global_experts, block_m, expert_mask
        )
    )


def fused_decode_sort_quant_1x128(
    hidden_states,
    topk_ids,
    topk_weights,
    *,
    global_experts,
    block_m,
    moebuf_dtype,
    accumulate,
    expert_mask=None,
    dbg_flags=0,
):
    if not inputs_ok(
        hidden_states, topk_ids, topk_weights, global_experts, block_m, expert_mask
    ):
        raise ValueError("fused_decode_sort_quant_1x128: unsupported inputs")
    co, r = _row()
    device = hidden_states.device
    tokens, topk = topk_ids.shape
    model_dim = hidden_states.shape[1]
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
