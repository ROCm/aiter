# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import os
from functools import cache

import torch
from torch import Tensor

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_gfx_runtime
from ..jit.utils.torch_guard import torch_compile_guard

MD_NAME = "module_activation"


@compile_ops("module_activation", develop=True)
def silu_and_mul(out: Tensor, input: Tensor, limit: float = 0.0) -> None: ...


_hip_silu_and_mul = silu_and_mul


@cache
def _flydsl_silu_backend():
    if get_gfx_runtime() != "gfx1250":
        return None
    from .flydsl.activation import silu_and_mul

    return silu_and_mul


if os.getenv("AITER_FLYDSL_SILU_MUL", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
):

    @torch_compile_guard(
        device="cuda",
        mutates_args=["out"],
        gen_fake=lambda *args, **kwargs: None,
        direct_eager=True,
    )
    def _dispatch_silu_and_mul(out: Tensor, input: Tensor, limit: float = 0.0) -> None:
        """Use FlyDSL for contiguous gfx1250 BF16 rows of whole 128-bit vectors."""
        backend = _flydsl_silu_backend()
        if (
            backend is not None
            and input.is_cuda
            and input.device == out.device
            and input.dtype == out.dtype == torch.bfloat16
            and input.ndim > 0
            and input.numel() > 0
            and input.size(-1) % 16 == 0
            and out.shape == (*input.shape[:-1], input.size(-1) // 2)
            and input.is_contiguous()
            and out.is_contiguous()
            and limit >= 0.0
        ):
            return backend(out, input, limit)
        return _hip_silu_and_mul(out, input, limit)

    silu_and_mul = _dispatch_silu_and_mul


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


@compile_ops("module_activation", develop=True)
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
    gfx950 only.
    """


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
