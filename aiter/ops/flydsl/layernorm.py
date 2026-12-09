# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Launch wrappers of the FlyDSL LayerNorm kernels (``kernels/layernorm.py``).

The kernels take contiguous ``[M, N]`` rows and contiguous ``[N]`` parameters
as bare pointers. The wrappers here check that contract and launch; ``aiter/ops/norm.py`` turns the arguments
of the public interfaces into such rows.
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


def _check_operand(
    name: str, t: Tensor, x: Tensor, numel: int, dtype: torch.dtype | None = None
) -> None:
    """``t`` is ``numel`` contiguous elements of ``dtype`` (by default x's) on
    x's device."""
    dtype = dtype or x.dtype
    if (
        t.numel() != numel
        or t.dtype != dtype
        or t.device != x.device
        or not t.is_contiguous()
    ):
        raise ValueError(
            f"{name} must be {numel} contiguous {dtype} elements on {x.device}, "
            f"got {tuple(t.shape)} {t.dtype} on {t.device}"
            f"{'' if t.is_contiguous() else ', not contiguous'}"
        )


def _check_rows(x: Tensor) -> None:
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
    _check_rows(x)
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
    # FlyDSL compiles for and launches on the current device.
    with torch.cuda.device(x.device):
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


@aot_factory("layernorm_add")
@functools.cache
def _layernorm_add_launcher(n: int, dtype_str: str, eps: float, x_bias: bool):
    from .kernels.layernorm import build_fused_add_layernorm_module

    return build_fused_add_layernorm_module(n, dtype_str, eps=eps, x_bias=x_bias)


def layernorm_add_rows(
    out: Tensor,
    x: Tensor,
    residual_in: Tensor,
    residual_out: Tensor,
    weight: Tensor,
    bias: Tensor,
    eps: float,
    x_bias: Tensor | None = None,
) -> None:
    """``residual_out[i] = x[i] + x_bias + residual_in[i]``, summed in fp32 and
    rounded, and ``out[i] = layer_norm(residual_out[i]) * weight + bias``, for
    contiguous ``[M, N]`` rows of fp16 or bf16 on a GPU. ``weight``, ``bias``
    and ``x_bias`` hold N elements.

    The kernel is compiled per ``(N, dtype, eps, has x_bias)``.
    """
    _check_rows(x)
    m, n = x.shape
    for name, t in (
        ("out", out),
        ("residual_in", residual_in),
        ("residual_out", residual_out),
    ):
        _check_operand(name, t, x, x.numel())
    _check_operand("weight", weight, x, n)
    _check_operand("bias", bias, x, n)
    if x_bias is not None:
        _check_operand("x_bias", x_bias, x, n)
    if m == 0 or n == 0:
        return
    elem = torch_to_fx_dtype(x.dtype)
    operands = (
        x,
        residual_in,
        weight,
        bias,
        out,
        residual_out,
        # Not read without x_bias.
        weight if x_bias is None else x_bias,
    )
    # FlyDSL compiles for and launches on the current device.
    with torch.cuda.device(x.device):
        _run_compiled(
            _layernorm_add_launcher.lazy(
                n, _DTYPE_STR[x.dtype], float(eps), x_bias is not None
            ),
            *(ptr_arg(t, elem) for t in operands),
            m,
            current_stream_arg(x.device),
            # A handle compiled on the JIT path launches only on its device.
            specialization_key=x.device,
        )


@aot_factory("layernorm_smoothquant")
@functools.cache
def _layernorm_smoothquant_launcher(
    n: int, dtype_str: str, eps: float, x_bias: bool, quant: str
):
    from .kernels.layernorm import build_layernorm_smoothquant_module

    return build_layernorm_smoothquant_module(
        n, dtype_str, quant, eps=eps, x_bias=x_bias
    )


@aot_factory("layernorm_add_smoothquant")
@functools.cache
def _layernorm_add_smoothquant_launcher(
    n: int, dtype_str: str, eps: float, x_bias: bool, quant: str
):
    from .kernels.layernorm import build_fused_add_layernorm_smoothquant_module

    return build_fused_add_layernorm_smoothquant_module(
        n, dtype_str, quant, eps=eps, x_bias=x_bias
    )


def layernorm_smoothquant_rows(
    out: Tensor,
    x: Tensor,
    xscale: Tensor,
    yscale: Tensor,
    weight: Tensor,
    bias: Tensor,
    eps: float,
    x_bias: Tensor | None = None,
    residual_in: Tensor | None = None,
    residual_out: Tensor | None = None,
) -> None:
    """``out[i] = quant(y[i] / yscale[i])`` with ``y[i] = (layer_norm(x[i] +
    x_bias) * weight + bias) * xscale`` and ``yscale[i] = max|y[i]| / quant
    max``, for contiguous ``[M, N]`` rows of fp16 or bf16 on a GPU. ``weight``,
    ``bias`` and ``x_bias`` hold N elements of that dtype, ``xscale`` N and
    ``yscale`` M fp32 elements. ``out`` is int8 (quant max 127, the quotient
    truncated) or the architecture's fp8 (its largest value, rounded).

    With ``residual_in`` and ``residual_out``, ``residual_out[i] = x[i] +
    x_bias + residual_in[i]``, summed in fp32 and rounded, is normalized
    instead of ``x[i] + x_bias``.

    The kernels are compiled per ``(N, dtype, eps, has x_bias, out dtype)``.
    """
    from aiter.utility import dtypes

    _check_rows(x)
    m, n = x.shape
    add = residual_in is not None
    if add != (residual_out is not None):
        raise ValueError("residual_in and residual_out go together")
    if out.dtype not in (torch.int8, dtypes.fp8):
        raise ValueError(f"out must be int8 or {dtypes.fp8}, got {out.dtype}")
    _check_operand("out", out, x, x.numel(), out.dtype)
    if add:
        _check_operand("residual_in", residual_in, x, x.numel())
        _check_operand("residual_out", residual_out, x, x.numel())
    _check_operand("xscale", xscale, x, n, torch.float32)
    _check_operand("yscale", yscale, x, m, torch.float32)
    _check_operand("weight", weight, x, n)
    _check_operand("bias", bias, x, n)
    if x_bias is not None:
        _check_operand("x_bias", x_bias, x, n)
    if m == 0 or n == 0:
        return
    key = (
        n,
        _DTYPE_STR[x.dtype],
        float(eps),
        x_bias is not None,
        "i8" if out.dtype == torch.int8 else "fp8",
    )
    elem = torch_to_fx_dtype(x.dtype)
    fp32 = torch_to_fx_dtype(torch.float32)
    # The kernel writes bytes.
    out_bytes = ptr_arg(out, torch_to_fx_dtype(torch.int8))
    tail = (
        # Not read without x_bias.
        ptr_arg(weight if x_bias is None else x_bias, elem),
        m,
        current_stream_arg(x.device),
    )
    # FlyDSL compiles for and launches on the current device.
    with torch.cuda.device(x.device):
        # A handle compiled on the JIT path launches only on its device.
        if add:
            _run_compiled(
                _layernorm_add_smoothquant_launcher.lazy(*key),
                ptr_arg(x, elem),
                ptr_arg(residual_in, elem),
                ptr_arg(weight, elem),
                ptr_arg(bias, elem),
                ptr_arg(xscale, fp32),
                out_bytes,
                ptr_arg(residual_out, elem),
                ptr_arg(yscale, fp32),
                *tail,
                specialization_key=x.device,
            )
        else:
            _run_compiled(
                _layernorm_smoothquant_launcher.lazy(*key),
                ptr_arg(x, elem),
                ptr_arg(weight, elem),
                ptr_arg(bias, elem),
                ptr_arg(xscale, fp32),
                out_bytes,
                ptr_arg(yscale, fp32),
                *tail,
                specialization_key=x.device,
            )
