# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One-stage fused MoE for many small experts (FlyDSL, gfx950): bf16, MXFP8 or MXFP6 (W6A6) experts.

    y[t] = sum_j w[t, j] * W2[e_tj] @ swiglu(W1g[e_tj] @ x[t], W1u[e_tj] @ x[t])

with the gpt-oss clamped SwiGLU (aiter ActivationType.Swiglu: alpha 1.702, gate and up clamped to the limit, +1
on the up half). One workgroup per 64-row block of one expert runs both GEMMs: the [rows * topk, I]
intermediate never reaches HBM, which is what makes this faster than the two-stage fused_moe when experts are
small (model dim 256). See op_tests/test_flydsl_fused_moe_onestage.py for timings.

Usage:
    weights = prepare_fused_moe_onestage_weights(w1, w2, fmt="mxfp6")   # once per layer
    y = flydsl_fused_moe_onestage(x, weights, topk_weight, topk_ids)     # per call

Formats ("bf16", "mxfp8", "mxfp6"): the MX ones quantize weights, x and the SwiGLU output per 32 values along
each GEMM's K, E8M0 scale 2^ceil(log2(amax / max)) (448 for E4M3, 7.5 for E2M3), round-half-even. All three
share one routing sort (kernels/fused_moe_onestage_common.py; aiter moe_sorting above 1024 experts).

Constraints: gfx950; model dim 256 or 512; inter dim a multiple of 128 (MX at D 512: 256); 1 <= topk <= min(E, 64);
every tensor on one GPU; fewer than 2^22 tokens at D 256 (2^21 at D 512). Routes whose expert id is outside [0, E) are dropped.
"""

from dataclasses import dataclass

import torch

FORMATS = ("bf16", "mxfp8", "mxfp6")
MODEL_DIMS = {"bf16": (256, 512), "mxfp8": (256, 512), "mxfp6": (256, 512)}
PREPARE_CHUNK = 64  # experts quantized at a time: bounds the fp32 temporaries of the MX quantization
# The kernels address with 32-bit offsets: weights below 2^31 elements, activations below 2 GiB (2^22 rows of
# D 256, 2^21 of D 512).
MAX_EXPERTS = 32766
MAX_WEIGHT_ELEMS = 2**31
MAX_TOKENS = 2**22  # at D 256; max_tokens(D) in general


def max_tokens(D: int) -> int:
    return MAX_TOKENS * 256 // D


MAX_TOPK = 64


def _kernel(fmt: str, D: int, inter: int):
    """The kernel module for fmt at model dim D and inter dim I.

    D 512 has its own scheduled kernels (kernels/fused_moe_onestage_*_d512.py) for the inter dims their
    supports() accepts; other shapes take the general kernels. A module owns its weight layout, so
    prepare_w and moe must come from the same module: both call this with the same (fmt, D, I).
    """
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")
    if D == 512:
        if fmt == "bf16":
            from .kernels import fused_moe_onestage_bf16_d512 as k
        elif fmt == "mxfp8":
            from .kernels import fused_moe_onestage_mxfp8_d512 as k
        else:
            from .kernels import fused_moe_onestage_mxfp6_d512 as k
        if k.supports(inter):
            return k
    if fmt == "bf16":
        from .kernels import fused_moe_onestage_bf16 as k
    elif fmt == "mxfp8":
        from .kernels import fused_moe_onestage_mxfp8 as k
    else:
        from .kernels import fused_moe_onestage_mxfp6 as k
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
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")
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
    # the MX kernels take chunks of D / 2 expert columns (32 per wave), bf16 128
    chunk = 128 if fmt == "bf16" else max(128, D // 2)
    if D not in MODEL_DIMS[fmt] or inter < chunk or inter % chunk:
        raise ValueError(
            f"{fmt} model dim must be one of {MODEL_DIMS[fmt]} and inter dim a positive multiple of {chunk}, "
            f"got D {D}, I {inter}"
        )
    if not 1 <= E <= MAX_EXPERTS:
        raise ValueError(f"expert count must be in [1, {MAX_EXPERTS}], got {E}")
    if w1.numel() >= MAX_WEIGHT_ELEMS:
        raise ValueError(
            f"w1 has {w1.numel()} elements; the kernels' 32-bit offsets take fewer than {MAX_WEIGHT_ELEMS}"
        )
    if (
        not (w1.is_floating_point() and w2.is_floating_point())
        or not w1.is_cuda
        or w1.device != w2.device
    ):
        raise ValueError("w1 and w2 must be float tensors on one GPU")
    kernel = _kernel(fmt, D, inter)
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
        hidden_states: contiguous bf16 [T, D], T < max_tokens(D) (2^22 at D 256, 2^21 at D 512).
        weights: from prepare_fused_moe_onestage_weights, on the hidden_states device.
        topk_weight: float [T, topk] routing weights (cast to fp32).
        topk_ids: integer [T, topk] expert ids in [0, E) (cast to int32); routes outside it are dropped.
            1 <= topk <= min(E, 64).
        swiglu_limit: the SwiGLU clamp (7 for gpt-oss-style experts).
        out: optional contiguous bf16 [T, D] destination (overwritten).

    Runs on the current stream of the hidden_states device.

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
    if (
        x.dtype != torch.bfloat16
        or x.dim() != 2
        or x.shape[1] != weights.model_dim
        or not x.is_contiguous()
    ):
        raise ValueError(
            f"hidden_states must be contiguous bf16 [T, {weights.model_dim}], got {x.dtype} {tuple(x.shape)}"
        )
    T = x.shape[0]
    if T >= max_tokens(weights.model_dim):
        raise ValueError(
            f"hidden_states has {T} rows; at most {max_tokens(weights.model_dim) - 1} at D {weights.model_dim}"
        )
    if (
        topk_ids.dim() != 2
        or topk_ids.shape[0] != T
        or topk_weight.shape != topk_ids.shape
    ):
        raise ValueError(
            f"topk_ids / topk_weight must be [T, topk], got {tuple(topk_ids.shape)} / {tuple(topk_weight.shape)}"
        )
    topk = topk_ids.shape[1]
    if not 1 <= topk <= min(weights.experts, MAX_TOPK):
        raise ValueError(
            f"topk must be in [1, min(E, {MAX_TOPK})] = [1, {min(weights.experts, MAX_TOPK)}], got {topk}"
        )
    if topk_ids.is_floating_point() or topk_ids.is_complex():
        raise ValueError(f"topk_ids must be integer, got {topk_ids.dtype}")
    dev = x.device
    tensors = [("topk_ids", topk_ids), ("topk_weight", topk_weight)]
    tensors += [(f"weights.tensors[{i}]", t) for i, t in enumerate(weights.tensors)]
    if out is not None:
        tensors.append(("out", out))
    if not x.is_cuda or any(t.device != dev for _, t in tensors):
        bad = [f"{n} on {t.device}" for n, t in tensors if t.device != dev]
        raise ValueError(
            f"every tensor must be on the hidden_states GPU ({dev}): {', '.join(bad) or 'not a GPU'}"
        )
    topk_ids = topk_ids.to(torch.int32).contiguous()
    topk_weight = topk_weight.float().contiguous()
    if out is None:
        out = torch.empty(T, weights.model_dim, dtype=torch.bfloat16, device=dev)
    elif (
        out.shape != (T, weights.model_dim)
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
    ):
        raise ValueError(f"out must be contiguous bf16 [T, {weights.model_dim}]")
    if T:
        _kernel(weights.fmt, weights.model_dim, weights.inter_dim).moe(
            x,
            weights.tensors,
            topk_weight,
            topk_ids,
            out,
            float(swiglu_limit),
            torch.cuda.current_stream(dev),
        )
    return out
