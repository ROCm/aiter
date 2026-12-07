# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL inverse RoPE + MXFP8 group quant for gfx1250.

Alternative to the HIP ``module_inverse_rope_group_quant`` kernel for the
row-major scale layout, bit-identical to it. ``aiter.ops.inverse_rope_group_quant``
selects it with ``AITER_FLYDSL_INV_ROPE_GROUP_QUANT=1`` on gfx1250, falling
back to HIP for any call :func:`flydsl_inverse_rope_group_quant_supported`
declines.
"""

import os

import torch

from aiter import dtypes
from aiter.ops.flydsl.kernels.inverse_rope_group_quant import (
    VEC,
    build_inverse_rope_group_quant,
)
from aiter.utility.dtypes import get_dtype_fp8

# 256 lanes x 4 passes: a block covers 8192 contiguous elements of a row. Swept
# on MI455X over (block, passes) at S = 1..16384; smaller blocks lose to the
# block dispatch rate at large S, larger ones to occupancy. Rows that 8192 does
# not divide take fewer passes.
BLOCK = 256
MAX_PASSES = 4
# DeepSeek-V4's head: the only geometry the HIP kernel instantiates.
HEAD_DIM = 512
ROPE_DIM = 64
# The kernel's buffer offsets are 32-bit byte offsets.
_MAX_BUFFER_BYTES = 1 << 31

ENV_SWITCH = "AITER_FLYDSL_INV_ROPE_GROUP_QUANT"


def flydsl_inverse_rope_group_quant_enabled() -> bool:
    """The env switch is on and the live GPU is gfx1250."""
    if os.environ.get(ENV_SWITCH, "0") != "1":
        return False
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() == "gfx1250"


def _contiguous_shape(t: torch.Tensor, shape) -> bool:
    return tuple(t.shape) == tuple(shape) and t.is_contiguous()


def flydsl_inverse_rope_group_quant_supported(
    o: torch.Tensor,
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    positions: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    num_groups: int,
    quant_group_size: int,
    scale_layout: str,
) -> bool:
    """Whether the FlyDSL kernel serves this call (else the caller uses HIP).

    Arguments are the op's, after its own validation and output allocation.
    Anything the HIP kernel would reject is declined too, so HIP raises it.
    """
    if scale_layout != "row" or o.dtype != torch.bfloat16 or not o.is_contiguous():
        return False
    s, h, head_dim = o.shape
    # The one geometry the HIP kernel instantiates (and so the one the
    # bit-identity claim covers).
    if head_dim != HEAD_DIM or tuple(cos_cache.shape[1:]) != (ROPE_DIM // 2,):
        return False
    if quant_group_size not in (32, 64, 128) or (h * head_dim) % (BLOCK * VEC):
        return False
    tensors = (o, x_fp8, x_scale, positions, cos_cache, sin_cache)
    if any(t.device != o.device for t in tensors):
        return False
    if not (
        cos_cache.dtype in (torch.float32, torch.bfloat16)
        and sin_cache.dtype == cos_cache.dtype
        and sin_cache.shape == cos_cache.shape
        and cos_cache.shape[0] > 0
        and cos_cache.is_contiguous()
        and sin_cache.is_contiguous()
        and positions.dtype == torch.int64
        and positions.dim() == 1
        and positions.is_contiguous()
        and positions.shape[0] >= s
        and x_fp8.dtype == get_dtype_fp8()
        and x_scale.dtype in (dtypes.fp8_e8m0, dtypes.u8)
    ):
        return False
    # Buffer offsets are 32-bit bytes; o is the largest buffer, cos/sin are
    # indexed by position.
    if max(o.nbytes, cos_cache.nbytes) > _MAX_BUFFER_BYTES:
        return False
    # 16-byte o / cos loads, 8-byte fp8 stores.
    if o.data_ptr() % 16 or x_fp8.data_ptr() % 8:
        return False
    if (cos_cache.data_ptr() | sin_cache.data_ptr()) % (4 * cos_cache.element_size()):
        return False
    d = h * head_dim // num_groups
    return _contiguous_shape(x_fp8, (s, num_groups, d)) and _contiguous_shape(
        x_scale, (s, num_groups, d // quant_group_size)
    )


def flydsl_inverse_rope_group_quant(
    o: torch.Tensor,
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    positions: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    quant_group_size: int,
) -> None:
    """Fill ``x_fp8`` / ``x_scale`` (row-major e8m0) from ``o``; see the op.

    Assumes :func:`flydsl_inverse_rope_group_quant_supported` holds.
    """
    import flydsl.expr as fx

    from aiter.ops.flydsl.kernels.tensor_shim import (
        _run_compiled,
        current_stream_arg,
        ptr_arg,
    )

    s, h, head_dim = o.shape
    if s == 0:
        return
    row = h * head_dim
    passes = MAX_PASSES
    while row % (BLOCK * VEC * passes):
        passes //= 2
    exe = build_inverse_rope_group_quant(
        h,
        head_dim,
        ROPE_DIM,
        quant_group_size,
        cos_cache.dtype == torch.float32,
        BLOCK,
        passes,
    )
    chunks = row // (BLOCK * VEC * passes)
    with torch.cuda.device(o.device):
        _run_compiled(
            exe,
            ptr_arg(o, fx.BFloat16),
            ptr_arg(x_fp8, fx.Int32),
            ptr_arg(x_scale, fx.Int8),
            ptr_arg(positions, fx.Int32),
            ptr_arg(cos_cache, fx.Int32),
            ptr_arg(sin_cache, fx.Int32),
            cos_cache.shape[0],
            s * chunks,
            current_stream_arg(o.device),
            specialization_key=o.device.index,
        )
