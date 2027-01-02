# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""One decode token's DeepSeek-V4.1 attention-output inverse RoPE fused with the
grouped BF16 wo_a projection, for gfx942, where wo_a runs in BF16 and so the FP8
``inverse_rope_group_quant`` path does not apply."""

import torch
from torch import Tensor

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_gfx_runtime
from ..utility import dtypes

__all__ = [
    "INVERSE_ROPE_GROUP_GEMV_SHAPE",
    "inverse_rope_group_gemv",
    "inverse_rope_group_gemv_supported",
]

# (heads, head_dim, rope_dim, groups, rank) the kernel is built for: DeepSeek-V4.1-Flash at TP4
INVERSE_ROPE_GROUP_GEMV_SHAPE = (16, 512, 64, 2, 1024)


@compile_ops(
    "module_inverse_rope_group_gemv_gfx942",
    fc_name="inverse_rope_group_gemv_gfx942",
    develop=True,
    mutates_args=["out"],
)
def _inverse_rope_group_gemv(
    out: Tensor,
    o: Tensor,
    weight: Tensor,
    cos_cache: Tensor,
    sin_cache: Tensor,
    positions: Tensor,
) -> None: ...


def inverse_rope_group_gemv_supported(
    o: Tensor, positions: Tensor, cos_cache: Tensor, sin_cache: Tensor, weight: Tensor
) -> bool:
    """Whether :func:`inverse_rope_group_gemv` takes these: gfx942, one contiguous
    16-byte aligned bf16 [1, 16, 512] row, a contiguous 16-byte aligned bf16
    [2, 1024, 4096] weight, matching 4-byte aligned bf16 [max_positions, 32]
    tables with unit column stride and an even row stride, and one int32 / int64
    position, all on one device."""
    heads, head_dim, rope, groups, rank = INVERSE_ROPE_GROUP_GEMV_SHAPE
    tensors = (o, positions, cos_cache, sin_cache, weight)
    return (
        o.is_cuda
        and all(t.layout == torch.strided and t.device == o.device for t in tensors)
        and o.dtype == weight.dtype == cos_cache.dtype == sin_cache.dtype == dtypes.bf16
        and tuple(o.shape) == (1, heads, head_dim)
        and tuple(weight.shape) == (groups, rank, heads * head_dim // groups)
        and o.is_contiguous()
        and weight.is_contiguous()
        and o.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
        and cos_cache.dim() == 2
        and cos_cache.shape[0] > 0
        and cos_cache.shape[1] == rope // 2
        and sin_cache.shape == cos_cache.shape
        and sin_cache.stride() == cos_cache.stride()
        and cos_cache.stride(1) == 1
        and cos_cache.stride(0) >= rope // 2
        and cos_cache.stride(0) % 2 == 0
        and cos_cache.data_ptr() % 4 == 0
        and sin_cache.data_ptr() % 4 == 0
        and tuple(positions.shape) == (1,)
        and positions.dtype in (torch.int32, torch.int64)
        and get_gfx_runtime() == "gfx942"
    )


def inverse_rope_group_gemv(
    o: Tensor, positions: Tensor, cos_cache: Tensor, sin_cache: Tensor, weight: Tensor
) -> Tensor:
    """One decode token's inverse RoPE and grouped BF16 projection, in one launch.

    The values of, in order:

        x = o.clone()
        x[..., -64:] = GPT-J inverse RoPE of x[..., -64:] at positions[0]
        out = torch.bmm(x.view(2, 1, 4096), weight.transpose(1, 2)).view(1, 2, 1024)

    where the rotation is e' = e*c + o*s, o' = o*c - e*s, each one fp32 FMA rounded
    to bf16 as in a separate in-place pass, and the projection accumulates in fp32
    and rounds once (its summation order is not torch.bmm's). ``o`` is not modified.
    ``cos_cache`` / ``sin_cache`` are the bf16 [max_positions, 32] tables; a
    position outside them gives zeros. Returns bf16 [1, 2, 1024].

    For eager and CUDA-graph callers. The op has no routed contract and no fake,
    and its support check reads ``data_ptr()``, so a ``torch.compile`` region
    that reaches it breaks the graph there.
    """
    if not inverse_rope_group_gemv_supported(
        o, positions, cos_cache, sin_cache, weight
    ):
        raise ValueError("inputs not supported by inverse_rope_group_gemv")
    _, _, _, groups, rank = INVERSE_ROPE_GROUP_GEMV_SHAPE
    # The JIT wrapper binds the current device's stream.
    with torch.cuda.device(o.device):
        out = torch.empty((1, groups, rank), dtype=o.dtype, device=o.device)
        _inverse_rope_group_gemv(out, o, weight, cos_cache, sin_cache, positions)
    return out
