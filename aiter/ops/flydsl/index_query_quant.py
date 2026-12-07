# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Fused index-query RoPE + FP8 quant + head-weight scale fold (FlyDSL, gfx1250).

``index_query_quant`` replaces the DeepSeek-V4.1 indexer's FP8 query path

    rope_cached_positions_fwd_inplace(query[..., -rope_dim:], ...)  # GPT-J
    q_fp8, q_scale = dynamic_per_token_scaled_quant(query rows)
    weights = scale_indexer_weights(weights, q_scale, weights_scale)  # ATOM

with one launch whose outputs match those three bit for bit. ``query`` is not
modified (the rotated bf16 values are never written back).
"""

import flydsl.expr as fx
import torch

from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.index_query_quant_gfx1250 import (
    build_index_query_quant_gfx1250,
    geometry_supported,
    heads_per_block,
)
from .kernels.tensor_shim import _run_compiled

__all__ = ["index_query_quant", "index_query_quant_supported"]

_MAX_GRID_Y = 65535
_SUPPORTED_GFX = ("gfx1250",)


def _freq_table(cache: torch.Tensor) -> torch.Tensor:
    """``[max_pos, rope_dim / 2]`` view of a ``[max_pos, (1, 1,) rope_dim / 2]`` table."""
    return cache.reshape(cache.shape[0], cache.shape[-1])


def index_query_quant_supported(
    query: torch.Tensor,
    weights: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    positions: torch.Tensor,
) -> bool:
    """Whether ``index_query_quant`` takes these arguments (dtype/shape/layout)
    on this GPU (gfx1250 only: OCP e4m3 via ``v_cvt_pk_fp8_f32``)."""
    if get_gfx_runtime() not in _SUPPORTED_GFX or not query.is_cuda:
        return False
    if any(t.device != query.device for t in (weights, cos_cache, sin_cache, positions)):
        return False
    if query.dim() != 3 or weights.dim() != 2 or positions.dim() != 1:
        return False
    tokens, heads, head_dim = query.shape
    if tuple(weights.shape) != (tokens, heads) or positions.shape[0] < tokens:
        return False
    if query.dtype != torch.bfloat16 or weights.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        return False
    if positions.dtype not in (torch.int32, torch.int64):
        return False
    if cos_cache.dtype != torch.bfloat16 or sin_cache.dtype != torch.bfloat16:
        return False
    if cos_cache.shape != sin_cache.shape or cos_cache.numel() == 0:
        return False
    if cos_cache.numel() != cos_cache.shape[0] * cos_cache.shape[-1]:
        return False
    if not (cos_cache.is_contiguous() and sin_cache.is_contiguous()):
        return False
    if not geometry_supported(head_dim, cos_cache.shape[-1] * 2):
        return False
    if query.stride(2) != 1 or query.stride(1) != head_dim:
        return False
    if weights.stride(1) != 1 or positions.stride(0) != 1:
        return False
    # 32-bit token strides; buffer descriptors are per block so total size is free.
    if max(query.stride(0), weights.stride(0), heads) >= 1 << 31:
        return False
    return -(-heads // heads_per_block(head_dim)) <= _MAX_GRID_Y


def index_query_quant(
    query: torch.Tensor,
    weights: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    positions: torch.Tensor,
    weights_scale: float,
    *,
    q_out: torch.Tensor | None = None,
    weights_out: torch.Tensor | None = None,
    scale_out: torch.Tensor | None = None,
):
    """RoPE, quantize and fold the per-row scale into the head weights, in one launch.

    Args:
        query: [T, H, D] bf16 index query before RoPE; heads and dims contiguous.
        weights: [T, H] bf16 / fp32 head weights (``weights_proj`` output).
        cos_cache, sin_cache: [max_pos, rope_dim / 2] bf16 (or ``[max_pos, 1, 1,
            rope_dim / 2]`` views). GPT-J pairs on the last ``rope_dim`` dims,
            ``reuse_freqs_front_part=True``, ``nope_first=False``; ``rope_dim``
            is twice the table width, so a full-width table is not accepted
            as such.
        positions: [T] int32 / int64 positions into the tables.
        weights_scale: constant folded into the weights (``head_dim**-0.5 *
            heads**-0.5`` in DeepSeek-V4.1).

    Returns:
        ``(q_fp8 [T, H, D] e4m3, weights_out [T, H] fp32, q_scale [T, H, 1] fp32)``
        with ``weights_out = weights * q_scale * weights_scale``.
    """
    if not index_query_quant_supported(
        query, weights, cos_cache, sin_cache, positions
    ):
        raise ValueError(
            "index_query_quant: unsupported arguments "
            f"query={tuple(query.shape)}/{query.dtype}/{query.stride()}, "
            f"weights={tuple(weights.shape)}/{weights.dtype}, "
            f"cos={tuple(cos_cache.shape)}/{cos_cache.dtype}, "
            f"positions={tuple(positions.shape)}/{positions.dtype}"
        )
    tokens, heads, head_dim = query.shape
    device = query.device
    if q_out is None:
        q_out = torch.empty(query.shape, dtype=dtypes.fp8, device=device)
    if weights_out is None:
        weights_out = torch.empty(tokens, heads, dtype=torch.float32, device=device)
    if scale_out is None:
        scale_out = torch.empty(tokens, heads, 1, dtype=torch.float32, device=device)
    for name, t, shape, dtype in (
        ("q_out", q_out, (tokens, heads, head_dim), dtypes.fp8),
        ("weights_out", weights_out, (tokens, heads), torch.float32),
        ("scale_out", scale_out, (tokens, heads, 1), torch.float32),
    ):
        if (
            tuple(t.shape) != shape
            or t.dtype != dtype
            or not t.is_contiguous()
            or t.device != device
        ):
            raise ValueError(f"index_query_quant: {name} must be contiguous {shape} {dtype}")
    if tokens == 0 or heads == 0:
        return q_out, weights_out, scale_out

    cos = _freq_table(cos_cache)
    sin = _freq_table(sin_cache)
    with torch.cuda.device(device):
        _run_compiled(
            build_index_query_quant_gfx1250(
                head_dim,
                cos.shape[1] * 2,
                positions.element_size(),
                weights.element_size(),
            ),
            query.data_ptr(),
            positions.data_ptr(),
            cos.data_ptr(),
            sin.data_ptr(),
            weights.data_ptr(),
            q_out.data_ptr(),
            scale_out.data_ptr(),
            weights_out.data_ptr(),
            tokens,
            heads,
            query.stride(0),
            weights.stride(0),
            float(weights_scale),
            fx.Stream(torch.cuda.current_stream(device)),
            # one compiled handle per device (a handle does not launch on another)
            specialization_key=(device.index,),
        )
    return q_out, weights_out, scale_out
