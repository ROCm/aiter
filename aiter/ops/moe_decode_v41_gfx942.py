# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
from torch import Tensor

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_gfx_runtime as get_gfx
from ..utility import dtypes

__all__ = [
    "MOE_BATCH1_GFX942_SHAPE",
    "MOE_SMALLBATCH_GFX942_MAX_TOKENS",
    "moe_batch1_gfx942",
    "moe_batch1_gfx942_supported",
    "moe_smallbatch_gfx942",
    "moe_smallbatch_gfx942_supported",
]

# (experts, routes, hidden, intermediate) the kernels are built for: DeepSeek-V4.1-Flash at
# TP4, 384 routed experts and the shared one, top 6 + 1
MOE_BATCH1_GFX942_SHAPE = (385, 7, 5120, 576)
# the small-batch kernels take 2 .. this many tokens
MOE_SMALLBATCH_GFX942_MAX_TOKENS = 16
# n, expert[i], start[i], count[i] of up to 16 x 7 items, the pairs by item, a valid flag a pair
_GROUP_INTS = 1 + 5 * MOE_SMALLBATCH_GFX942_MAX_TOKENS * 7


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


@compile_ops(
    "module_moe_decode_v41_gfx942", fc_name="moe_smallbatch_gfx942_prep", develop=True
)
def _sb_prep(
    xs: Tensor,
    xscale: Tensor,
    grp: Tensor,
    x: Tensor,
    topk_ids: Tensor,
    count: Tensor,
    has_count: bool,
) -> None: ...


@compile_ops(
    "module_moe_decode_v41_gfx942", fc_name="moe_smallbatch_gfx942_gateup", develop=True
)
def _sb_gateup(
    act: Tensor,
    xs: Tensor,
    xscale: Tensor,
    grp: Tensor,
    w1: Tensor,
    w1_scale: Tensor,
    limit: float,
) -> None: ...


@compile_ops(
    "module_moe_decode_v41_gfx942", fc_name="moe_smallbatch_gfx942_down", develop=True
)
def _sb_down(
    terms: Tensor,
    act: Tensor,
    grp: Tensor,
    w2: Tensor,
    w2_scale: Tensor,
    topk_weight: Tensor,
) -> None: ...


@compile_ops(
    "module_moe_decode_v41_gfx942", fc_name="moe_smallbatch_gfx942_sum", develop=True
)
def _sb_sum(out: Tensor, terms: Tensor, grp: Tensor) -> None: ...


def _weights_supported(w1, w2, w1_scale, w2_scale, swiglu_limit) -> bool:
    experts, _, hidden, inter = MOE_BATCH1_GFX942_SHAPE
    return (
        swiglu_limit is not None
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
    )


def moe_smallbatch_gfx942_supported(
    hidden_states: Tensor,
    w1: Tensor,
    w2: Tensor,
    w1_scale: Tensor | None,
    w2_scale: Tensor | None,
    topk_ids: Tensor,
    topk_weight: Tensor,
    swiglu_limit: float | None,
) -> bool:
    """Whether :func:`moe_smallbatch_gfx942` takes these: what
    :func:`moe_batch1_gfx942_supported` requires, for 2 to 16 contiguous tokens
    [T, 5120] with int32 ids and fp32 weights [T, 7]."""
    _, topk, hidden, _ = MOE_BATCH1_GFX942_SHAPE
    if hidden_states.dim() != 2:
        return False
    tokens = hidden_states.shape[0]
    return (
        2 <= tokens <= MOE_SMALLBATCH_GFX942_MAX_TOKENS
        and hidden_states.dtype == dtypes.bf16
        and hidden_states.shape[1] == hidden
        and hidden_states.is_contiguous()
        and hidden_states.data_ptr() % 16 == 0
        and _weights_supported(w1, w2, w1_scale, w2_scale, swiglu_limit)
        and topk_ids.dtype == dtypes.i32
        and tuple(topk_ids.shape) == (tokens, topk)
        and topk_ids.is_contiguous()
        and topk_weight.dtype == dtypes.fp32
        and tuple(topk_weight.shape) == (tokens, topk)
        and topk_weight.is_contiguous()
        and get_gfx() == "gfx942"
    )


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


def moe_smallbatch_gfx942(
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
    """2 to 16 decode tokens' MoE, [T, 5120] bf16, in four launches.

    Each token and route gets :func:`moe_batch1_gfx942`'s arithmetic, so each
    output row has the bits that function returns for that token. A prep launch
    splits the tokens into FP8 halves and groups the routes by expert, so
    gate-up and Down read each expert's weights once for up to 8 of its tokens;
    Down stores each route's bf16 term and a last launch sums each token's terms
    in route order. No sort, atomics or zero-fill. Routes with a negative id,
    and every route of the rows at and past num_local_tokens (an int32 CUDA
    tensor), add nothing; those rows come out zero. Check
    :func:`moe_smallbatch_gfx942_supported` first.
    """
    _, topk, hidden, inter = MOE_BATCH1_GFX942_SHAPE
    tokens = hidden_states.shape[0]
    device = hidden_states.device
    xs = torch.empty((tokens, 2, hidden), dtype=torch.uint8, device=device)
    xscale = torch.empty((tokens,), dtype=dtypes.fp32, device=device)
    grp = torch.empty((_GROUP_INTS,), dtype=dtypes.i32, device=device)
    act = torch.empty((tokens * topk, inter), dtype=dtypes.bf16, device=device)
    terms = torch.empty((tokens * topk, hidden), dtype=dtypes.bf16, device=device)
    out = torch.empty((tokens, hidden), dtype=dtypes.bf16, device=device)
    has_count = num_local_tokens is not None
    count = num_local_tokens if has_count else topk_ids
    _sb_prep(xs, xscale, grp, hidden_states, topk_ids, count, has_count)
    _sb_gateup(act, xs, xscale, grp, w1, w1_scale, float(swiglu_limit))
    _sb_down(terms, act, grp, w2, w2_scale, topk_weight)
    _sb_sum(out, terms, grp)
    return out
