# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Launch wrappers of the FlyDSL LayerNorm kernels (``kernels/layernorm.py``).

The kernels take bare pointers to contiguous ``[M, N]`` rows and contiguous
``[N]`` affine parameters of one dtype. The wrappers here check that contract
and launch; ``aiter/ops/norm.py`` turns the arguments of the public interfaces
into such rows.
"""

import functools

import torch
from torch import Tensor

from .aot_launch import aot_factory
from .kernels.tensor_shim import (
    _run_compiled,
    current_stream_arg,
    ptr_arg,
    torch_to_fx_dtype,
)

_DTYPE_STR = {torch.float16: "f16", torch.bfloat16: "bf16"}


@aot_factory("layernorm")
@functools.cache
def _layernorm_launcher(n: int, dtype_str: str, eps: float, x_bias: bool):
    from .kernels.layernorm import build_layernorm_module

    return build_layernorm_module(n, dtype_str, eps=eps, x_bias=x_bias)


def _check_operand(name: str, t: Tensor, x: Tensor, numel: int) -> None:
    """``t`` is ``numel`` contiguous elements of x's dtype on x's device."""
    if (
        t.numel() != numel
        or t.dtype != x.dtype
        or t.device != x.device
        or not t.is_contiguous()
    ):
        raise ValueError(
            f"{name} must be {numel} contiguous {x.dtype} elements on {x.device}, "
            f"got {tuple(t.shape)} {t.dtype} on {t.device}"
            f"{'' if t.is_contiguous() else ', not contiguous'}"
        )


def layernorm_rows(
    out: Tensor,
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    eps: float,
    x_bias: Tensor | None = None,
) -> None:
    """``out[i] = layer_norm(x[i] + x_bias) * weight + bias`` for contiguous
    ``[M, N]`` rows of fp16 or bf16 on a GPU. ``weight``, ``bias`` and
    ``x_bias`` hold N elements; ``x_bias`` is added in fp32.

    The kernel is compiled per ``(N, dtype, eps, has x_bias)``.
    """
    if (
        x.dim() != 2
        or not x.is_contiguous()
        or x.dtype not in _DTYPE_STR
        or x.device.type != "cuda"
    ):
        raise ValueError(
            "x must be contiguous [M, N] fp16 or bf16 rows on a GPU, got "
            f"{tuple(x.shape)} {x.dtype} on {x.device}"
            f"{'' if x.is_contiguous() else ', not contiguous'}"
        )
    _check_operand("out", out, x, x.numel())
    _check_operand("weight", weight, x, x.shape[1])
    _check_operand("bias", bias, x, x.shape[1])
    m, n = x.shape
    if x_bias is not None:
        _check_operand("x_bias", x_bias, x, n)
    if m == 0 or n == 0:
        return
    elem = torch_to_fx_dtype(x.dtype)
    operands = [ptr_arg(t, elem) for t in (x, weight, bias, out)]
    if x_bias is not None:
        operands.append(ptr_arg(x_bias, elem))
    _run_compiled(
        _layernorm_launcher.lazy(
            n, _DTYPE_STR[x.dtype], float(eps), x_bias is not None
        ),
        *operands,
        m,
        current_stream_arg(x.device),
        # A handle compiled on the JIT path launches only on its device.
        specialization_key=x.device,
    )
