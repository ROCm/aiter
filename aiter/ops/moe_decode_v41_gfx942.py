# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
from torch import Tensor

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_gfx_runtime as get_gfx
from ..utility import dtypes

__all__ = [
    "MOE_BATCH1_GFX942_SHAPE",
    "moe_batch1_gfx942",
    "moe_batch1_gfx942_supported",
]

# (experts, routes, hidden, intermediate) the kernels are built for: DeepSeek-V4.1-Flash at
# TP4, 384 routed experts and the shared one, top 6 + 1
MOE_BATCH1_GFX942_SHAPE = (385, 7, 5120, 576)


@compile_ops(
    "module_moe_decode_v41_gfx942", fc_name="moe_batch1_gfx942_gateup", develop=True
)
def _gateup(
    act: Tensor,
    x: Tensor,
    w1: Tensor,
    w1_scale: Tensor,
    topk_ids: Tensor,
    limit: float,
    count: Tensor,
    has_count: bool,
) -> None: ...


@compile_ops(
    "module_moe_decode_v41_gfx942", fc_name="moe_batch1_gfx942_down", develop=True
)
def _down(
    out: Tensor,
    act: Tensor,
    w2: Tensor,
    w2_scale: Tensor,
    topk_ids: Tensor,
    topk_weight: Tensor,
    count: Tensor,
    has_count: bool,
) -> None: ...


def moe_batch1_gfx942_supported(
    hidden_states: Tensor,
    w1: Tensor,
    w2: Tensor,
    w1_scale: Tensor | None,
    w2_scale: Tensor | None,
    topk_ids: Tensor,
    topk_weight: Tensor,
    swiglu_limit: float | None,
) -> bool:
    """Whether :func:`moe_batch1_gfx942` takes these: gfx942, one 16-byte aligned bf16
    token, int32 ids and fp32 weights of its 7 routes, contiguous preshuffled
    per-channel FP8 w1 [385, 1152, 5120] / w2 [385, 5120, 576] with fp32 row scales,
    and a SiLU clamp."""
    experts, topk, hidden, inter = MOE_BATCH1_GFX942_SHAPE
    return (
        swiglu_limit is not None
        and hidden_states.dtype == dtypes.bf16
        and hidden_states.numel() == hidden
        and hidden_states.is_contiguous()
        and hidden_states.data_ptr() % 16 == 0
        and w1.dtype == dtypes.fp8
        and tuple(w1.shape) == (experts, 2 * inter, hidden)
        and w1.is_contiguous()
        and w1.data_ptr() % 16 == 0
        and w2.dtype == dtypes.fp8
        and tuple(w2.shape) == (experts, hidden, inter)
        and w2.is_contiguous()
        and w2.data_ptr() % 16 == 0
        and w1_scale is not None
        and w1_scale.dtype == dtypes.fp32
        and w1_scale.numel() == experts * 2 * inter
        and w1_scale.is_contiguous()
        and w2_scale is not None
        and w2_scale.dtype == dtypes.fp32
        and w2_scale.numel() == experts * hidden
        and w2_scale.is_contiguous()
        and w2_scale.data_ptr() % 16 == 0
        and topk_ids.dtype == dtypes.i32
        and topk_ids.numel() == topk
        and topk_ids.is_contiguous()
        and topk_weight.dtype == dtypes.fp32
        and topk_weight.numel() == topk
        and topk_weight.is_contiguous()
        and get_gfx() == "gfx942"
    )


def moe_batch1_gfx942(
    hidden_states: Tensor,
    w1: Tensor,
    w2: Tensor,
    topk_weight: Tensor,
    topk_ids: Tensor,
    w1_scale: Tensor,
    w2_scale: Tensor,
    swiglu_limit: float,
    num_local_tokens: Tensor | None = None,
) -> Tensor:
    """One decode token's MoE, [1, 5120] bf16, in two launches.

    Gate-up splits the bf16 token losslessly into two FP8 halves, so its fp8 x fp8
    products are exact and its activations differ from the FP8-to-bf16 FlyDSL
    kernel's only in fp32 summation order. Down rounds each route's weighted term to
    bf16, as FlyDSL does, but sums the seven terms in route order in fp32 instead of
    adding them into the output with bf16 atomics: no zero-fill, and the same bits on
    every run. A route whose id is negative or past the last expert, or every route
    when num_local_tokens (an int32 CUDA tensor) holds 0, reads no weight and adds
    nothing. Check :func:`moe_batch1_gfx942_supported` first.
    """
    _, topk, hidden, inter = MOE_BATCH1_GFX942_SHAPE
    device = hidden_states.device
    act = torch.empty((topk, inter), dtype=dtypes.bf16, device=device)
    out = torch.empty((1, hidden), dtype=dtypes.bf16, device=device)
    has_count = num_local_tokens is not None
    count = num_local_tokens if has_count else topk_ids
    _gateup(
        act,
        hidden_states,
        w1,
        w1_scale,
        topk_ids,
        float(swiglu_limit),
        count,
        has_count,
    )
    _down(out, act, w2, w2_scale, topk_ids, topk_weight, count, has_count)
    return out
