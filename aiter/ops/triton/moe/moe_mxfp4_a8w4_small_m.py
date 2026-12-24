# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""MXFP4 routed-expert MoE forward with MXFP8 activations for 1 and 2 tokens, Gluon
kernels (gfx950)."""

import functools
import math

import torch

from aiter.ops.triton._gluon_kernels.gfx950.moe.moe_mxfp4_a8w4_small_m import (
    _moe_mxfp4_a8w4_m1_activate_gluon_kernel,
    _moe_mxfp4_a8w4_m1_down_gluon_kernel,
    _moe_mxfp4_a8w4_m1_gate_up_gluon_kernel,
    _moe_mxfp4_a8w4_m2_activate_gluon_kernel,
    _moe_mxfp4_a8w4_m2_down_gluon_kernel,
    _moe_mxfp4_a8w4_m2_gate_up_gluon_kernel,
)
from aiter.ops.triton.utils._triton.arch_info import get_arch
from aiter.ops.triton.utils.device_info import get_num_xcds
from aiter.ops.triton.utils.fast_launch import fast_launch
from aiter.ops.triton.utils.moe_config_utils import get_moe_dispatch

__all__ = ["moe_mxfp4_a8w4_small_m"]

_MAX_TOKENS = 2
_LAUNCH = ("num_warps", "waves_per_eu")

_m1_gate_up = fast_launch(_moe_mxfp4_a8w4_m1_gate_up_gluon_kernel)
_m1_activate = fast_launch(_moe_mxfp4_a8w4_m1_activate_gluon_kernel)
_m1_down = fast_launch(_moe_mxfp4_a8w4_m1_down_gluon_kernel)
_m2_gate_up = fast_launch(_moe_mxfp4_a8w4_m2_gate_up_gluon_kernel)
_m2_activate = fast_launch(_moe_mxfp4_a8w4_m2_activate_gluon_kernel)
_m2_down = fast_launch(_moe_mxfp4_a8w4_m2_down_gluon_kernel)


@functools.cache
def _config(name: str) -> dict:
    """Pinned launch values of one kernel (constexpr names upper case)."""
    cfg = get_moe_dispatch("MOE-MXFP4-A8W4-SMALL-M", get_arch(), "gluon").get(name)
    if cfg is None:
        raise NotImplementedError(
            f"moe_mxfp4_a8w4_small_m: no pinned config '{name}' for this arch"
        )
    return {k if k in _LAUNCH else k.upper(): v for k, v in cfg.items()}


def _forward_m1(
    x, w1, w1_scale, w2, w2_scale, topk_weights, topk_ids, limit, out, shape
):
    """One token: one program per (route, N tile, K split), then the group
    activations, then the down projection of all routes per output tile."""
    gate, act, down = _config("m1_gate_up"), _config("m1_activate"), _config("m1_down")
    hidden, inter, top_k = shape["HIDDEN"], shape["INTER"], shape["TOP_K"]
    xcds = get_num_xcds()
    splits = hidden // gate["SPLIT_K"]
    partial = torch.empty(
        (top_k, inter // 32, splits, 64), dtype=torch.float32, device=x.device
    )
    q = torch.empty((top_k, inter), dtype=torch.float8_e4m3fn, device=x.device)
    q_scale = torch.empty((top_k, inter // 32), dtype=torch.uint32, device=x.device)
    _m1_gate_up[(splits * (2 * inter // gate["BLOCK_N"]) * top_k,)](
        x,
        w1,
        w1_scale,
        topk_ids,
        partial,
        **shape,
        NUM_XCDS=xcds,
        enable_fp_fusion=False,
        **gate,
    )
    _m1_activate[(top_k * (inter // 32),)](
        partial,
        q,
        q_scale,
        limit,
        HIDDEN=hidden,
        INTER=inter,
        TOP_K=top_k,
        SPLIT_K=gate["SPLIT_K"],
        NUM_XCDS=xcds,
        enable_fp_fusion=False,
        **act,
    )
    _m1_down[(hidden // down["BLOCK_N"],)](
        q,
        q_scale,
        w2,
        w2_scale,
        topk_ids,
        topk_weights,
        out,
        **shape,
        NUM_XCDS=xcds,
        **down,
    )


def _forward_m2(
    x, w1, w1_scale, w2, w2_scale, topk_weights, topk_ids, limit, out, shape
):
    """One program per (N tile, K split, route), then the group activations, then
    the down projection of a token's routes per output tile."""
    gate, act, down = _config("m2_gate_up"), _config("m2_activate"), _config("m2_down")
    hidden, inter = shape["HIDDEN"], shape["INTER"]
    tokens = x.shape[0]
    routes = tokens * shape["TOP_K"]
    splits = hidden // gate["BLOCK_K"]
    partial = torch.empty(
        (routes, splits, 2 * inter), dtype=torch.float32, device=x.device
    )
    q = torch.empty((routes, inter), dtype=torch.float8_e4m3fn, device=x.device)
    q_scale = torch.empty((routes, inter // 32), dtype=torch.int32, device=x.device)
    _m2_gate_up[(2 * inter // gate["BLOCK_N"], splits, routes)](
        x, w1, w1_scale, topk_ids, partial, **shape, enable_fp_fusion=False, **gate
    )
    _m2_activate[(routes, inter // 32)](
        partial,
        q,
        q_scale,
        limit,
        HIDDEN=hidden,
        INTER=inter,
        BLOCK_K=gate["BLOCK_K"],
        enable_fp_fusion=False,
        **act,
    )
    _m2_down[(hidden // down["BLOCK_N"], tokens)](
        q,
        q_scale,
        w2,
        w2_scale,
        topk_ids,
        topk_weights,
        out,
        **shape,
        NUM_XCDS=get_num_xcds(),
        enable_fp_fusion=False,
        **down,
    )


def _check_weight(name, weight, numel, device):
    if weight.element_size() != 1 or weight.numel() != numel:
        raise ValueError(
            f"moe_mxfp4_a8w4_small_m: {name} must hold {numel} one-byte values, "
            f"got {weight.numel()} of {weight.dtype}"
        )
    if not weight.is_contiguous() or weight.device != device:
        raise ValueError(
            f"moe_mxfp4_a8w4_small_m: {name} must be contiguous and on the device of x"
        )


def moe_mxfp4_a8w4_small_m(
    x: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    swiglu_limit: float,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """MXFP4 routed-expert MoE with MXFP8 activations and clamped SwiGLU, for 1 or 2
    tokens.

    For each route (token t, expert e): x_t is quantized to MXFP8 (E4M3 values with one
    power-of-two scale per 32 values); gate and up are x_t @ deq(W1_e)^T in FP32;
    act = SiLU(min(gate, limit)) * clamp(up, -limit, limit), quantized to MXFP8;
    y = act @ deq(W2_e)^T in FP32. The output is the sum over the routes, in route
    order, of bf16(w * y). The call does not synchronize with the host, so it can be
    captured in a CUDA graph.

    With E experts, hidden size H, intermediate size I and top-k K:

    Args:
        x: bf16 [T, H] token activations, T = 1 or 2.
        w1: one-byte [E, 2 * I, H / 2] MXFP4 gate and up weights in the layout of
            ``aiter.ops.shuffle.shuffle_weight_a16w4(w, 16, True)``.
        w1_scale: one-byte E8M0 scales of w1, E * 2 * I * H / 32 values in the
            layout of ``aiter.ops.shuffle.shuffle_scale_a16w4(s, E, True)``.
        w2: one-byte [E, H, I / 2] MXFP4 down weights in the layout of
            ``shuffle_weight_a16w4(w, 16, False)``.
        w2_scale: one-byte E8M0 scales of w2, E * H * S values (S = I / 32 rounded
            up to a multiple of 8) in the layout of
            ``shuffle_scale_a16w4(s, E, False)``.
        topk_weights: fp32 [T, K] routing weights.
        topk_ids: int32 [T, K] expert ids. A route with an id outside [0, E) adds
            nothing.
        swiglu_limit: positive finite clamp of the gate and up values.
        output: optional contiguous bf16 [T, H] destination.

    Returns:
        bf16 [T, H]: ``output`` when given, else a new tensor.

    Limits: with the gfx950 configs, H a multiple of 1024, I a multiple of 128 and
    K at most 16 (the kernels assert these at compile time); all tensors contiguous
    and on one device. gfx950 only (pinned configs).
    """
    if x.dim() != 2 or not 1 <= x.shape[0] <= _MAX_TOKENS or w1.dim() != 3:
        raise ValueError(
            f"moe_mxfp4_a8w4_small_m: x must be [1 or 2, H] and w1 [E, 2 * I, H / 2], "
            f"got {list(x.shape)} and {list(w1.shape)}"
        )
    tokens, hidden = x.shape
    experts, inter, top_k = w1.shape[0], w1.shape[1] // 2, topk_ids.shape[-1]
    if x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise TypeError("moe_mxfp4_a8w4_small_m: x must be contiguous bf16")
    if (
        topk_ids.shape != (tokens, top_k)
        or topk_ids.dtype != torch.int32
        or not topk_ids.is_contiguous()
    ):
        raise ValueError(
            f"moe_mxfp4_a8w4_small_m: topk_ids must be contiguous int32 "
            f"[{tokens}, K]"
        )
    if (
        topk_weights.shape != (tokens, top_k)
        or topk_weights.dtype != torch.float32
        or not topk_weights.is_contiguous()
    ):
        raise ValueError(
            f"moe_mxfp4_a8w4_small_m: topk_weights must be contiguous fp32 "
            f"[{tokens}, {top_k}]"
        )
    if topk_ids.device != x.device or topk_weights.device != x.device:
        raise ValueError("moe_mxfp4_a8w4_small_m: all tensors must be on one device")
    # Scale bytes per w2 row: the shuffled layout pads the K groups to 8.
    w2_scale_cols = (inter // 32 + 7) // 8 * 8
    _check_weight("w1", w1, experts * 2 * inter * hidden // 2, x.device)
    _check_weight("w2", w2, experts * hidden * inter // 2, x.device)
    _check_weight("w1_scale", w1_scale, experts * 2 * inter * hidden // 32, x.device)
    _check_weight("w2_scale", w2_scale, experts * hidden * w2_scale_cols, x.device)
    limit = float(swiglu_limit)
    if not 0 < limit < math.inf:
        raise ValueError(
            f"moe_mxfp4_a8w4_small_m: swiglu_limit must be positive and finite, "
            f"got {swiglu_limit}"
        )
    if output is None:
        output = torch.empty((tokens, hidden), dtype=torch.bfloat16, device=x.device)
    elif (
        output.shape != (tokens, hidden)
        or output.dtype != torch.bfloat16
        or output.device != x.device
        or not output.is_contiguous()
    ):
        raise ValueError(
            f"moe_mxfp4_a8w4_small_m: output must be contiguous bf16 "
            f"[{tokens}, {hidden}] on the device of x"
        )
    # The model dimensions are constexpr arguments of the kernels.
    shape = {"HIDDEN": hidden, "INTER": inter, "EXPERTS": experts, "TOP_K": top_k}
    forward = _forward_m1 if tokens == 1 else _forward_m2
    forward(
        x,
        w1.view(torch.uint8),
        w1_scale.view(torch.uint8),
        w2.view(torch.uint8),
        w2_scale.view(torch.uint8),
        topk_weights,
        topk_ids,
        limit,
        output,
        shape,
    )
    return output
