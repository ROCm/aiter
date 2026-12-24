# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
from torch import Tensor

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_gfx_runtime as get_gfx
from ..utility import dtypes

__all__ = [
    "DSV41_INDEXER_QUERY_SHAPE",
    "dsv41_indexer_query",
    "dsv41_indexer_query_supported",
]

# (heads, head_dim, q_lora_rank, rope_dim) the kernel is built for
DSV41_INDEXER_QUERY_SHAPE = (32, 128, 1280, 64)


@compile_ops("module_dsv41_indexer_query", fc_name="dsv41_indexer_query", develop=True)
def _dsv41_indexer_query(
    q_out: Tensor,
    q_scale_out: Tensor,
    scaled_out: Tensor,
    qr: Tensor,
    qr_scale: Tensor,
    weight: Tensor,
    w_scale: Tensor,
    head_weights: Tensor,
    weights_scale: float,
    cos: Tensor,
    sin: Tensor,
    positions: Tensor,
) -> None: ...


def dsv41_indexer_query_supported(
    qr: Tensor, weight: Tensor, cos: Tensor, positions: Tensor
) -> bool:
    """Whether :func:`dsv41_indexer_query` takes these: gfx942, one 16-byte
    aligned fp8 qr row of 1280, a contiguous fp8 [4096, 1280] weight, bf16
    cos / sin rows of 32 and int32 / int64 positions."""
    heads, head_dim, q_lora, rope = DSV41_INDEXER_QUERY_SHAPE
    return (
        qr.dtype == dtypes.fp8
        and qr.numel() == q_lora
        and qr.is_contiguous()
        and qr.data_ptr() % 16 == 0
        and weight.dtype == dtypes.fp8
        and tuple(weight.shape) == (heads * head_dim, q_lora)
        and weight.is_contiguous()
        and cos.dtype == dtypes.bf16
        and cos.shape[-1] == rope // 2
        and positions.dtype in (torch.int32, torch.int64)
        and positions.numel() >= 1
        and get_gfx() == "gfx942"
    )


def dsv41_indexer_query(
    qr: Tensor,
    qr_scale: Tensor,
    weight: Tensor,
    w_scale: Tensor,
    head_weights: Tensor,
    weights_scale: float,
    cos: Tensor,
    sin: Tensor,
    positions: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """One decode token's DeepSeek-V4.1 indexer query, in one launch.

    The same values as, in order:

        y = gemm_a8w8_bpreshuffle(qr, weight, qr_scale, w_scale)  # [1, 4096] bf16
        y = GPT-J RoPE of each 128-wide head's last 64 dims at positions[0]
        q, q_scale = dynamic_per_token_scaled_quant of each head's 128 values
        scaled = (head_weights * q_scale) * weights_scale  # fp32

    ``qr`` is the fp8 [1, 1280] row with its fp32 scale, ``weight`` the
    preshuffled (``shuffle_weight(w, layout=(16, 16))``) fp8 [4096, 1280] wq_b
    with ``w_scale`` [4096], ``head_weights`` bf16 [32] and ``cos`` / ``sin``
    bf16 [max_positions, 32]. Returns ``q`` fp8 [1, 32, 128], ``q_scale`` fp32
    [32, 1] and ``scaled`` fp32 [1, 32]. gfx942; check
    :func:`dsv41_indexer_query_supported` first.
    """
    heads, head_dim, _, _ = DSV41_INDEXER_QUERY_SHAPE
    q = torch.empty((1, heads, head_dim), dtype=dtypes.fp8, device=qr.device)
    q_scale = torch.empty((heads, 1), dtype=dtypes.fp32, device=qr.device)
    scaled = torch.empty((1, heads), dtype=dtypes.fp32, device=qr.device)
    _dsv41_indexer_query(
        q,
        q_scale,
        scaled,
        qr,
        qr_scale,
        weight,
        w_scale,
        head_weights,
        float(weights_scale),
        cos,
        sin,
        positions,
    )
    return q, q_scale, scaled
