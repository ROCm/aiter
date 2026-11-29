# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Whole-forward block-FP8 (128x128 weight scale) MoE backend for decode steps (gfx950)."""

from __future__ import annotations

import functools

import torch
from torch import Tensor

#: Routing block: one 16-row MFMA tile per sorted block.
BLOCK_M = 16
#: Most tokens per call: each expert then has one sorted block.
MAX_TOKENS = 16


@functools.lru_cache(maxsize=64)
def _compile(model_dim: int, inter_dim: int, experts: int, topk: int):
    from .kernels.moe_blockscale_decode import compile_moe_blockscale

    return compile_moe_blockscale(
        model_dim=model_dim,
        inter_dim=inter_dim,
        experts=experts,
        topk=topk,
    )


def moe_bs_decode_forward(
    x: Tensor,
    topk_ids: Tensor,
    topk_weights: Tensor,
    w1: Tensor,
    w1_scale: Tensor,
    w2: Tensor,
    w2_scale: Tensor,
    *,
    out: Tensor | None = None,
    expert_mask: Tensor | None = None,
    dispatch_policy: int = 0,
) -> Tensor:
    """bf16 x [T, D]; fp8 w1 [E, 2I, D] (gate, then up) and w2 [E, D, I] in
    ``shuffle_weight(w, (16, 16))`` layout with f32 128x128 block scales."""
    from aiter.fused_moe import moe_sorting
    from aiter.moev2.execute.output import (
        _validate_output_buffer_metadata,
        _validate_output_buffer_no_overlap,
    )

    if x.dtype != torch.bfloat16:
        raise NotImplementedError(f"flydsl_bsdecode: activation dtype {x.dtype}")
    if not x.is_contiguous():
        raise NotImplementedError("flydsl_bsdecode: activations must be contiguous")
    if w1.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
        raise NotImplementedError("flydsl_bsdecode: weights must be fp8 e4m3")
    if not (w1.is_contiguous() and w2.is_contiguous()):
        raise NotImplementedError("flydsl_bsdecode: weights must be contiguous")
    if not (w1_scale.is_contiguous() and w2_scale.is_contiguous()):
        raise NotImplementedError("flydsl_bsdecode: scales must be contiguous")
    if x.shape[1] % 128 or w1.shape[2] % 128 or (w1.shape[1] // 2) % 128:
        raise NotImplementedError(
            "flydsl_bsdecode: model and inter dims must be multiples of 128, got "
            f"x {tuple(x.shape)}, w1 {tuple(w1.shape)}"
        )
    T, D = x.shape
    E, I2, K = w1.shape
    inter = I2 // 2
    topk = int(topk_ids.shape[1])
    if K != D or w2.shape != (E, D, inter):
        raise NotImplementedError(
            f"flydsl_bsdecode: w1 {tuple(w1.shape)} / w2 {tuple(w2.shape)} "
            f"do not match x {tuple(x.shape)}"
        )
    if (
        w1_scale.dtype != torch.float32
        or w2_scale.dtype != torch.float32
        or tuple(w1_scale.shape) != (E, 2 * inter // 128, D // 128)
        or tuple(w2_scale.shape) != (E, D // 128, inter // 128)
    ):
        raise NotImplementedError(
            "flydsl_bsdecode: scales must be f32 [E, N/128, K/128], got "
            f"{tuple(w1_scale.shape)} / {tuple(w2_scale.shape)} {w1_scale.dtype}"
        )
    if topk_ids.shape != topk_weights.shape or topk_ids.shape[0] != T:
        raise NotImplementedError(
            f"flydsl_bsdecode: topk ids {tuple(topk_ids.shape)} and weights "
            f"{tuple(topk_weights.shape)} do not match {T} tokens"
        )
    if T > MAX_TOKENS:
        raise NotImplementedError(
            f"flydsl_bsdecode: {T} tokens; the decode layer takes at most {MAX_TOKENS}"
        )
    if out is None:
        out = torch.empty_like(x)
    else:
        # Stage 1 zeroes ``out`` while other CTAs still read ``x``.
        _validate_output_buffer_metadata(out, (T, D), torch.bfloat16, x.device)
        _validate_output_buffer_no_overlap(out, x)
    if T == 0:
        return out
    ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.int()
    weights = (
        topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()
    )
    global_e = int(expert_mask.numel()) if expert_mask is not None else E
    # Stage 1 zeroes ``out``, so the sort's moe_buf is not needed.
    sorted_ids, sorted_weights, sorted_eids, num_valid, _ = moe_sorting(
        ids,
        weights,
        global_e,
        D,
        x.dtype,
        BLOCK_M,
        expert_mask,
        dispatch_policy=dispatch_policy,
        accumulate=False,
    )
    _compile(D, inter, E, topk)(
        out,
        x,
        w1.view(-1),
        w1_scale.view(-1),
        w2.view(-1),
        w2_scale.view(-1),
        sorted_ids,
        sorted_weights,
        sorted_eids,
        num_valid,
        T,
        stream=torch.cuda.current_stream(),
    )
    return out


def run_moe_bs_decode_impl(request, config_string: str) -> Tensor:
    """``fused_moe`` backend for ``impl__flydsl_bsdecode__default`` rows."""
    from aiter import ActivationType, QuantType
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if config_string != "default":
        raise NotImplementedError(f"flydsl_bsdecode: unknown config {config_string!r}")
    gate_mode = getattr(request.gate_mode, "value", request.gate_mode)
    w1, w2 = request.w1, request.w2
    unsupported = None
    if get_gfx_runtime() != "gfx950":
        unsupported = f"arch {get_gfx_runtime()}"
    elif QuantType(request.quant_type) != QuantType.per_1x128:
        unsupported = f"quant type {request.quant_type}"
    elif ActivationType(request.activation) != ActivationType.Silu:
        unsupported = f"activation {request.activation}"
    elif w1.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
        unsupported = "weights other than fp8 e4m3"
    elif not (getattr(w1, "is_shuffled", False) and getattr(w2, "is_shuffled", False)):
        unsupported = "weights not marked is_shuffled"
    elif request.expert_mask is not None:
        unsupported = "expert parallelism (expert_mask)"
    elif request.bias1 is not None or request.bias2 is not None:
        unsupported = "per-expert bias"
    elif request.doweight_stage1:
        unsupported = "doweight_stage1=True"
    elif request.a1_scale is not None or request.a2_scale is not None:
        unsupported = "prequantized activations"
    elif request.hidden_pad or request.intermediate_pad:
        unsupported = "hidden/intermediate padding"
    elif gate_mode not in (None, "separated"):
        unsupported = f"gate mode {gate_mode!r}"
    elif request.hidden_states.dtype != torch.bfloat16 or request.dtype not in (
        None,
        torch.bfloat16,
    ):
        unsupported = "activations / output other than bf16"
    elif request.ksplit:
        unsupported = "split-K"
    elif request.swiglu_limit:
        unsupported = "swiglu_limit"
    elif request.block_size_m not in (None, BLOCK_M):
        unsupported = f"block_size_M={request.block_size_m} (only {BLOCK_M} is tuned)"
    if unsupported is not None:
        raise NotImplementedError(
            f"flydsl_bsdecode whole-forward backend: {unsupported}"
        )
    return moe_bs_decode_forward(
        request.hidden_states,
        request.topk_ids,
        request.topk_weight,
        w1,
        request.w1_scale,
        w2,
        request.w2_scale,
        out=getattr(request, "output", None),
        dispatch_policy=int(request.moe_sorting_dispatch_policy or 0),
    )
