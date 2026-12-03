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
def _layernorm_launcher(n: int, dtype_str: str, eps: float):
    from .kernels.layernorm import build_layernorm_module

    return build_layernorm_module(n, dtype_str, eps=eps)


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
    out: Tensor, x: Tensor, weight: Tensor, bias: Tensor, eps: float
) -> None:
    """``out[i] = layer_norm(x[i]) * weight + bias`` for contiguous ``[M, N]``
    rows of fp16 or bf16 on a GPU. ``weight`` and ``bias`` hold N elements.

    The kernel is compiled per ``(N, dtype, eps)``.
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
    if m == 0 or n == 0:
        return
    elem = torch_to_fx_dtype(x.dtype)
    _run_compiled(
        _layernorm_launcher.lazy(n, _DTYPE_STR[x.dtype], float(eps)),
        ptr_arg(x, elem),
        ptr_arg(weight, elem),
        ptr_arg(bias, elem),
        ptr_arg(out, elem),
        m,
        current_stream_arg(x.device),
        # A handle compiled on the JIT path launches only on its device.
        specialization_key=x.device,
    )
