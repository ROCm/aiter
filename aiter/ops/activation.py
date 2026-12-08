# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import os as _os

from torch import Tensor

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_gfx_runtime as _get_gfx_runtime
from ..jit.utils.torch_guard import torch_compile_guard as _torch_compile_guard

MD_NAME = "module_activation"


@compile_ops("module_activation", develop=True)
def silu_and_mul(out: Tensor, input: Tensor, limit: float = 0.0) -> None: ...


@compile_ops("module_activation", develop=True)
def swiglu_and_mul(out: Tensor, input: Tensor) -> None: ...


@compile_ops("module_activation", develop=True)
def silu_and_mul_bias(
    out: Tensor, input: Tensor, expert_ids: Tensor, bias: Tensor
) -> None: ...


@compile_ops("module_activation", develop=True)
def swiglu_and_mul_bias(
    out: Tensor, input: Tensor, expert_ids: Tensor, bias: Tensor
) -> None: ...


@compile_ops("module_activation", develop=True)
def gelu_and_mul_bias(
    out: Tensor, input: Tensor, expert_ids: Tensor, bias: Tensor
) -> None: ...


@compile_ops("module_activation", develop=True)
def scaled_silu_and_mul(out: Tensor, input: Tensor, scale: Tensor) -> None: ...


@compile_ops("module_activation", fc_name="silu_and_mul_mxfp8", develop=True)
def _silu_and_mul_mxfp8_hip(
    out: Tensor, input: Tensor, scale: Tensor, limit: float = 0.0
) -> None: ...


def _silu_and_mul_mxfp8_use_flydsl() -> bool:
    """FlyDSL on gfx1250, where the HIP kernel (gfx950 only) refuses to run.
    ``AITER_FLYDSL_SILU_MUL_MXFP8=1`` forces it (an error off gfx1250), ``=0``
    keeps the HIP path everywhere."""
    env = _os.environ.get("AITER_FLYDSL_SILU_MUL_MXFP8", "").strip()
    if env:
        if env not in ("0", "1"):
            raise ValueError(f"AITER_FLYDSL_SILU_MUL_MXFP8 must be 0 or 1, got {env!r}")
        return env == "1"
    return _get_gfx_runtime() == "gfx1250"


# Outside the backend choice, so a compiling caller sees one opaque op.
@_torch_compile_guard(mutates_args=["out", "scale"])
def silu_and_mul_mxfp8(
    out: Tensor, input: Tensor, scale: Tensor, limit: float = 0.0
) -> None:
    """``silu_and_mul`` with a group-32 MXFP8 output, in one launch.

    ``input`` ``[..., 2 * d]`` BF16 (``[gate | up]``, ``d`` a multiple of 32),
    ``out`` ``[..., d]`` FP8 E4M3 and ``scale`` ``[..., d / 32]`` E8M0
    (``float8_e8m0fnu``, or ``uint8`` holding the E8M0 bytes), all contiguous on
    one GPU; scales are row-major. The product is
    rounded to BF16 as ``silu_and_mul`` does and quantized from those BF16
    values (amax floor 1e-10, E8M0 = ceil_pow2(amax / 448), E4M3 RNE), so the
    result is bit for bit ``silu_and_mul`` followed by that quant. Unlike
    ``silu_and_mul_quant`` (FP32 scale of the FP32 product) the scale is E8M0.
    gfx950 (HIP) and gfx1250 (FlyDSL).

    On gfx1250 this runs the FlyDSL kernel
    (``aiter.ops.flydsl.silu_and_mul_mxfp8``, same contract and bytes);
    ``AITER_FLYDSL_SILU_MUL_MXFP8`` overrides the choice (``1`` FlyDSL, ``0`` HIP).
    """
    if _silu_and_mul_mxfp8_use_flydsl():
        from .flydsl.silu_and_mul_mxfp8 import flydsl_silu_and_mul_mxfp8

        flydsl_silu_and_mul_mxfp8(out, input, scale, limit)
    else:
        _silu_and_mul_mxfp8_hip(out, input, scale, limit)


@compile_ops("module_activation", develop=True)
def silu_and_mul_quant(
    out: Tensor,
    input: Tensor,
    scale: Tensor,
    group_size: int,
    limit: float = 0.0,
    shuffle_scale: bool = False,
) -> None: ...


@compile_ops("module_activation", develop=True)
def situv2_and_mul_quant(
    out: Tensor,
    input: Tensor,
    scale: Tensor,
    group_size: int,
    beta: float,
    linear_beta: float,
    shuffle_scale: bool = False,
) -> None:
    """Apply SiTUv2 and per-token FP8 quantization.

    All tensors must be contiguous ROCm tensors. ``input`` is BF16 with shape
    ``[..., 2 * d]`` where ``d`` is divisible by 8, ``out`` is FP8 with
    ``input.numel() / 2`` elements, and ``scale`` is FP32 with one element per
    token. Only ``group_size == d`` and ``shuffle_scale=False`` are supported.
    """


@compile_ops("module_activation", develop=True)
def gelu_and_mul(out: Tensor, input: Tensor) -> None: ...


@compile_ops("module_activation", develop=True)
def gelu_tanh_and_mul(out: Tensor, input: Tensor) -> None: ...


@compile_ops("module_activation", develop=True)
def gelu_fast(out: Tensor, input: Tensor) -> None: ...


@compile_ops("module_activation", develop=True)
def relu2(out: Tensor, input: Tensor) -> None: ...
