# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One-stage fused MoE for many small experts (FlyDSL, gfx950): bf16, MXFP8 or MXFP6 (W6A6) experts.

    y[t] = sum_j w[t, j] * W2[e_tj] @ swiglu(W1g[e_tj] @ x[t], W1u[e_tj] @ x[t])

with the gpt-oss clamped SwiGLU (aiter ActivationType.Swiglu: alpha 1.702, gate and up clamped to the limit, +1
on the up half). One workgroup per 64-row block of one expert runs both GEMMs: the [rows * topk, I]
intermediate never reaches HBM, which is what makes this faster than the two-stage fused_moe when experts are
small (model dim 256). Measured at 173520 rows x top-6 over 768 experts, I 1280 (MAGI-2-preview's expert-parallel
call) on MI355X: bf16 2.09 ms, MXFP8 1.36 ms, MXFP6 1.03 ms.

Usage:
    weights = prepare_fused_moe_onestage_weights(w1, w2, fmt="mxfp6")   # once per layer
    y = flydsl_fused_moe_onestage(x, weights, topk_weight, topk_ids)     # per call

Formats ("bf16", "mxfp8", "mxfp6"): the MX ones quantize weights, x and the SwiGLU output per 32 values along
each GEMM's K, E8M0 scale 2^ceil(log2(amax / max)) (448 for E4M3, 7.5 for E2M3), round-half-even. Each kernel
runs its own routing sort (aiter moe_sorting above 1024 experts for the MX kernels).

Constraints: gfx950; model dim 256; inter dim a multiple of 128; topk_ids int32 in [0, E).
"""

from dataclasses import dataclass

import torch

FORMATS = ("bf16", "mxfp8", "mxfp6")
MODEL_DIM = 256
PREPARE_CHUNK = 64  # experts quantized at a time: bounds the fp32 temporaries of the MX quantization


def _kernel(fmt: str):
    if fmt == "bf16":
        from .kernels import fused_moe_onestage_bf16 as k
    elif fmt == "mxfp8":
        from .kernels import fused_moe_onestage_mxfp8 as k
    elif fmt == "mxfp6":
        from .kernels import fused_moe_onestage_mxfp6 as k
    else:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")
    return k


@dataclass(frozen=True)
class FusedMoeOnestageWeights:
    """A layer's experts in one kernel's layout (prepare_fused_moe_onestage_weights)."""

    fmt: str
    experts: int
    model_dim: int
    inter_dim: int
    tensors: tuple


def prepare_fused_moe_onestage_weights(
    w1: torch.Tensor, w2: torch.Tensor, *, fmt: str = "bf16"
) -> FusedMoeOnestageWeights:
    """Convert a layer's expert weights, once, for flydsl_fused_moe_onestage.

    Args:
        w1: float [E, 2I, D], gate rows first.
        w2: float [E, D, I], on the w1 device.
        fmt: "bf16", "mxfp8" or "mxfp6".

    The MX formats are quantized PREPARE_CHUNK experts at a time. The caller may free w1 / w2 afterwards.
    """
    kernel = _kernel(fmt)
    if w1.dim() != 3 or w2.dim() != 3:
        raise ValueError(
            f"w1 must be [E, 2I, D] and w2 [E, D, I], got {tuple(w1.shape)} and {tuple(w2.shape)}"
        )
    E, two_i, D = w1.shape
    inter = two_i // 2
    if two_i % 2 or w2.shape != (E, D, inter):
        raise ValueError(
            f"w1 must be [E, 2I, D] and w2 [E, D, I], got {tuple(w1.shape)} and {tuple(w2.shape)}"
        )
    if D != MODEL_DIM or inter % 128:
        raise ValueError(
            f"model dim must be {MODEL_DIM} and inter dim a multiple of 128, got D {D}, I {inter}"
        )
    if (
        not (w1.is_floating_point() and w2.is_floating_point())
        or w1.device != w2.device
    ):
        raise ValueError("w1 and w2 must be float tensors on one device")
    with torch.no_grad():
        if fmt == "bf16":
            tensors = kernel.prepare_w(w1, w2)
        else:
            parts = [
                kernel.prepare_w(w1[e : e + PREPARE_CHUNK], w2[e : e + PREPARE_CHUNK])
                for e in range(0, E, PREPARE_CHUNK)
            ]
            tensors = tuple(
                torch.cat([p[i] for p in parts]) for i in range(len(parts[0]))
            )
    return FusedMoeOnestageWeights(
        fmt=fmt, experts=E, model_dim=D, inter_dim=inter, tensors=tensors
    )


def flydsl_fused_moe_onestage(
    hidden_states: torch.Tensor,
    weights: FusedMoeOnestageWeights,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    swiglu_limit: float = 7.0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """The routed-expert sum of one MoE layer.

    Args:
        hidden_states: contiguous bf16 [T, D].
        weights: from prepare_fused_moe_onestage_weights.
        topk_weight: float [T, topk] routing weights (cast to fp32).
        topk_ids: int32 [T, topk] expert ids in [0, E).
        swiglu_limit: the SwiGLU clamp (7 for gpt-oss-style experts).
        out: optional contiguous bf16 [T, D] destination (overwritten).

    Returns:
        bf16 [T, D].
    """
    from aiter.jit.utils.chip_info import get_gfx_runtime

    if get_gfx_runtime() != "gfx950":
        raise RuntimeError(
            f"flydsl_fused_moe_onestage runs on gfx950 only, not {get_gfx_runtime()}"
        )
    if not isinstance(weights, FusedMoeOnestageWeights):
        raise TypeError(
            f"weights must be FusedMoeOnestageWeights, got {type(weights).__name__}"
        )
    x = hidden_states
    T = x.shape[0]
    if (
        x.dtype != torch.bfloat16
        or x.dim() != 2
        or x.shape[1] != weights.model_dim
        or not x.is_contiguous()
    ):
        raise ValueError(
            f"hidden_states must be contiguous bf16 [T, {weights.model_dim}], got {x.dtype} {tuple(x.shape)}"
        )
    if (
        topk_ids.dim() != 2
        or topk_ids.shape[0] != T
        or topk_weight.shape != topk_ids.shape
    ):
        raise ValueError(
            f"topk_ids / topk_weight must be [T, topk], got {tuple(topk_ids.shape)} / {tuple(topk_weight.shape)}"
        )
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    topk_weight = topk_weight.float().contiguous()
    if out is None:
        out = torch.empty(T, weights.model_dim, dtype=torch.bfloat16, device=x.device)
    elif (
        out.shape != (T, weights.model_dim)
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
    ):
        raise ValueError(f"out must be contiguous bf16 [T, {weights.model_dim}]")
    if T:
        _kernel(weights.fmt).moe(
            x,
            weights.tensors,
            topk_weight,
            topk_ids.contiguous(),
            out,
            swiglu_limit=swiglu_limit,
        )
    return out
