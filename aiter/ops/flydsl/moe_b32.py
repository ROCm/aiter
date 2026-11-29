# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Whole-forward FP8 MoE with 32x32-block weight scales (gfx950).

The layer is an fp8 (E4M3) MoE whose weights carry one f32 scale per 32x32
block, the format vLLM's ``refine_fp8_moe_block_shape`` produces when a TP
shard splits a 128x128 checkpoint block (Qwen3.8-Flash-Next FP8 at TP4: 160
intermediate rows a rank), with the weights kept row-major ``[E, N, K]``. The
kernels are the vendored FlyDSL two-stage layer (``kernels.moe_b32``): stage 1
runs gate/up from the bf16 tokens with SiLU into the intermediate, stage 2 the
down projection with the routed weights and bf16 atomics into the output. Both
stages upconvert each fp8 code with its block's scale in the kernel; no
prequantized activation or preshuffled weight is involved.

The entry sorts routes with aiter's ``moe_sorting`` into ``block_m``-row
blocks, then launches the layer. It writes the caller's ``out`` in place (each
row zero where no route of this rank lands) and is free of host
synchronization, so it can be captured in a CUDA/HIP graph after one warm-up
call: the first call for a shape compiles the kernels (cached per shape).
"""

from __future__ import annotations

import functools

import torch
from torch import Tensor

#: Routing block of the decode shapes this backend is first used for (vLLM's
#: TP4 block-FP8 decode sorts 4-48 rows into 16-row blocks).
BLOCK_M = 16


@functools.lru_cache(maxsize=64)
def _compile(model_dim: int, inter_dim: int, experts: int, topk: int, block_m: int):
    from .kernels.moe_b32 import compile_moe_fp8_b32

    return compile_moe_fp8_b32(
        model_dim=model_dim,
        inter_dim=inter_dim,
        experts=experts,
        topk=topk,
        block_m=block_m,
    )


def moe_b32_forward(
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
    block_m: int = BLOCK_M,
    dispatch_policy: int = 0,
) -> Tensor:
    """FP8 32x32-block MoE layer: ``sum_k w_k * W2[e_k] act(W13[e_k] x)``.

    x bf16 ``[T, D]``; topk_ids / topk_weights ``[T, topk]``; w1 fp8
    ``[E, 2I, D]`` (gate rows, then up rows) and w2 fp8 ``[E, D, I]`` row-major,
    each code multiplied by its 32x32 block's f32 scale; their scales f32
    ``[E, 2I/32, D/32]`` and ``[E, D/32, I/32]``. Returns bf16 ``[T, D]``; rows
    without a local route are zero. ``D`` must be a multiple of 512 at
    ``block_m=16`` (stage 1's four-K-wave small-batch tile) and of 256 at
    ``block_m=32/64``. The first call for a shape compiles the kernels; call it
    once before capturing a graph.
    """
    from aiter.fused_moe import moe_sorting

    if x.dtype != torch.bfloat16:
        raise NotImplementedError(f"flydsl_b32: activation dtype {x.dtype}")
    if not x.is_contiguous() or x.dim() != 2:
        raise NotImplementedError("flydsl_b32: activations must be contiguous 2-D")
    if w1.dtype != torch.float8_e4m3fn or w2.dtype != torch.float8_e4m3fn:
        raise NotImplementedError("flydsl_b32: weights must be fp8 e4m3")
    if not (w1.is_contiguous() and w2.is_contiguous()):
        raise NotImplementedError("flydsl_b32: weights must be contiguous")
    if not (w1_scale.is_contiguous() and w2_scale.is_contiguous()):
        raise NotImplementedError("flydsl_b32: scales must be contiguous")
    if topk_ids.dim() != 2:
        raise NotImplementedError("flydsl_b32: topk_ids must be 2-D [T, topk]")
    T, D = x.shape
    if topk_ids.shape[0] != T:
        raise NotImplementedError(
            f"flydsl_b32: topk ids have {topk_ids.shape[0]} rows, activations {T}"
        )
    E, I2, K = w1.shape
    inter = I2 // 2
    topk = int(topk_ids.shape[1])
    if topk < 1:
        raise NotImplementedError("flydsl_b32: topk must be at least 1")
    if block_m not in (16, 32, 64):
        raise NotImplementedError(f"flydsl_b32: block_m {block_m} must be 16, 32 or 64")
    tensors = (topk_ids, topk_weights, w1, w1_scale, w2, w2_scale)
    if any(t.device != x.device for t in tensors):
        raise NotImplementedError(
            "flydsl_b32: all tensors must be on the activation device"
        )
    if K != D or w2.shape != (E, D, inter):
        raise NotImplementedError(
            f"flydsl_b32: w1 {tuple(w1.shape)} / w2 {tuple(w2.shape)} "
            f"do not match x {tuple(x.shape)}"
        )
    # Stage 1's K waves: block_m 16 also builds the at-most-four-token 16-column
    # tile with four K-waves (4 * 128 = 512); block_m 32/64 use the two-wave tile
    # (2 * 128 = 256). D=768 passes the 256-wide builders but fails the four-wave
    # assert, so keep 512 only for block_m 16 (test_model_768_block_m_64_matches_reference).
    k_align = 512 if block_m == 16 else 256
    if D % k_align or inter % 32:
        raise NotImplementedError(
            f"flydsl_b32: model {D} dim must be a multiple of {k_align} "
            f"at block_m {block_m} and inter {inter} of 32"
        )
    if (
        w1_scale.dtype != torch.float32
        or w2_scale.dtype != torch.float32
        or tuple(w1_scale.shape) != (E, 2 * inter // 32, D // 32)
        or tuple(w2_scale.shape) != (E, D // 32, inter // 32)
    ):
        raise NotImplementedError(
            "flydsl_b32: weight scales must be f32 [E, N/32, K/32], got "
            f"{tuple(w1_scale.shape)} / {tuple(w2_scale.shape)} {w1_scale.dtype}"
        )
    if topk_ids.shape != topk_weights.shape:
        raise NotImplementedError(
            f"flydsl_b32: topk ids {tuple(topk_ids.shape)} and weights "
            f"{tuple(topk_weights.shape)} differ"
        )
    if expert_mask is not None:
        raise NotImplementedError("flydsl_b32: expert parallelism is not supported")
    if out is None:
        out = torch.empty_like(x)
    if (
        out.dtype != x.dtype
        or out.shape != x.shape
        or out.device != x.device
        or not out.is_contiguous()
    ):
        raise NotImplementedError(
            "flydsl_b32: out must be a contiguous bf16 [T, D] tensor on the activation device"
        )
    if T == 0:
        return out
    # ``int()``/``float()`` are no-ops on the int32/fp32 tensors the public op
    # contract passes; the copies only exist for direct callers with other dtypes.
    ids = (topk_ids if topk_ids.dtype == torch.int32 else topk_ids.int()).contiguous()
    weights = (
        topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()
    ).contiguous()
    # The layer zeroes ``out`` itself and writes every route there, so the
    # sort's atomic [T, D] moe_buf is dead: ask for the non-accumulating sort
    # and do not hand it a buffer.
    sorted_ids, sorted_weights, sorted_eids, num_valid, _ = moe_sorting(
        ids,
        weights,
        E,
        D,
        x.dtype,
        block_m,
        None,
        dispatch_policy=dispatch_policy,
        accumulate=False,
    )
    _compile(D, inter, E, topk, block_m)(
        out,
        x,
        w1,
        w1_scale,
        w2,
        w2_scale,
        sorted_ids,
        sorted_weights,
        sorted_eids,
        num_valid,
        T,
    )
    return out
