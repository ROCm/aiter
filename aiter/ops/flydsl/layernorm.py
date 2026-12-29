# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Launch wrappers of the FlyDSL LayerNorm kernels (``kernels/layernorm.py``).

The kernels take ``[M, N]`` rows, each contiguous, with a row stride per
tensor, and contiguous ``[N]`` parameters, all as bare pointers. The wrappers
here check that contract and launch; ``aiter/ops/norm.py`` turns the arguments
of the public interfaces into such rows.
"""

import functools

import torch
from torch import Tensor

from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.tensor_shim import (
    _run_compiled,
    current_stream_arg,
    ptr_arg,
    torch_to_fx_dtype,
)

_DTYPE_STR = {torch.float16: "f16", torch.bfloat16: "bf16"}


@aot_factory("layernorm")
@functools.cache
def _layernorm_launcher(
    n: int, dtype_str: str, eps: float, x_bias: bool, large_batch: bool
):
    from .kernels.layernorm import build_layernorm_module

    return build_layernorm_module(
        n, dtype_str, eps=eps, x_bias=x_bias, large_batch=large_batch
    )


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


# The kernel offsets a thread's row inside its block of up to 8 rows in 32
# bits.
MAX_ROW_STRIDE = 1 << 27


def _check_rows(
    name: str,
    t: Tensor,
    x: Tensor,
    dtype: torch.dtype | None = None,
    written: bool = False,
) -> None:
    """``t`` holds x's ``[M, N]`` rows as ``dtype`` (by default x's) on x's
    device: each row contiguous, at a row stride the kernel can address, and,
    for a tensor the kernel writes, not overlapping the next row."""
    dtype = dtype or x.dtype
    if (
        t.shape != x.shape
        or t.dtype != dtype
        or t.device != x.device
        or not (t.is_contiguous() or _addressable(t, written))
    ):
        raise ValueError(
            f"{name} must be {tuple(x.shape)} rows of contiguous {dtype} elements "
            f"on {x.device}, at most {MAX_ROW_STRIDE} elements apart"
            f"{' and not overlapping' if written else ''}, got {tuple(t.shape)} "
            f"{t.dtype} on {t.device} with strides {tuple(t.stride())}"
        )


def _addressable(t: Tensor, written: bool) -> bool:
    """Whether the kernel can address the rows of ``[M, N]`` ``t`` in place."""
    m, n = t.shape
    return (n <= 1 or t.stride(1) == 1) and (
        m <= 1 or (n if written else 0) <= t.stride(0) <= MAX_ROW_STRIDE
    )


def _check_input(x: Tensor) -> None:
    if (
        x.dim() != 2
        or x.dtype not in _DTYPE_STR
        or x.device.type != "cuda"
        or not (x.is_contiguous() or _addressable(x, False))
    ):
        raise ValueError(
            "x must be [M, N] rows of contiguous fp16 or bf16 elements on a GPU, "
            f"at most {MAX_ROW_STRIDE} elements apart, got {tuple(x.shape)} "
            f"{x.dtype} on {x.device} with strides {tuple(x.stride())}"
        )


def _row_stride(t: Tensor) -> int:
    """The row stride of checked rows in elements; a single row has none."""
    return t.shape[1] if t.is_contiguous() or t.shape[0] <= 1 else t.stride(0)


def _launch(launcher, device: torch.device, *args) -> None:
    """Launch on ``device``. FlyDSL compiles for and launches on the current
    device, so ``device`` is made current when it is not."""
    # A handle compiled on the JIT path launches only on its device.
    if device.index == torch.cuda.current_device():
        _run_compiled(launcher, *args, specialization_key=device)
    else:
        with torch.cuda.device(device):
            _run_compiled(launcher, *args, specialization_key=device)


def layernorm_rows(
    out: Tensor,
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    eps: float,
    x_bias: Tensor | None = None,
) -> None:
    """``out[i] = layer_norm(x[i] + x_bias) * weight + bias`` for ``[M, N]``
    rows of fp16 or bf16 on a GPU; ``x`` and ``out`` may each have a row
    stride. ``weight``, ``bias`` and ``x_bias`` hold N elements; ``x_bias`` is
    added in fp32.

    The kernel is compiled per ``(N, dtype, eps, has x_bias, large_batch)``.
    """
    _check_input(x)
    _check_rows("out", out, x, written=True)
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
    device = x.device
    large_batch = (
        n == 4096 and m >= 1024 and x_bias is None and get_gfx_runtime() == "gfx950"
    )
    _launch(
        _layernorm_launcher.lazy(
            n, _DTYPE_STR[x.dtype], float(eps), x_bias is not None, large_batch
        ),
        device,
        *operands,
        _row_stride(x),
        _row_stride(out),
        m,
        current_stream_arg(device),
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
    ``[M, N]`` rows of fp16 or bf16 on a GPU, each of the four tensors with
    its own row stride. ``weight``, ``bias`` and ``x_bias`` hold N elements.

    The kernel is compiled per ``(N, dtype, eps, has x_bias)``.
    """
    _check_input(x)
    m, n = x.shape
    _check_rows("residual_in", residual_in, x)
    _check_rows("out", out, x, written=True)
    _check_rows("residual_out", residual_out, x, written=True)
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
    device = x.device
    _launch(
        _layernorm_add_launcher.lazy(
            n, _DTYPE_STR[x.dtype], float(eps), x_bias is not None
        ),
        device,
        *[ptr_arg(t, elem) for t in operands],
        _row_stride(x),
        _row_stride(residual_in),
        _row_stride(out),
        _row_stride(residual_out),
        m,
        current_stream_arg(device),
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
    max``, for ``[M, N]`` rows of fp16 or bf16 on a GPU, each tensor of rows
    with its own row stride. ``weight``, ``bias`` and ``x_bias`` hold N
    elements of that dtype, ``xscale`` N and ``yscale`` M contiguous fp32
    elements. ``out`` is int8 (quant max 127, the quotient
    truncated) or the architecture's fp8 (its largest value, rounded).

    With ``residual_in`` and ``residual_out``, ``residual_out[i] = x[i] +
    x_bias + residual_in[i]``, summed in fp32 and rounded, is normalized
    instead of ``x[i] + x_bias``.

    The kernels are compiled per ``(N, dtype, eps, has x_bias, out dtype)``.
    """
    from aiter.utility import dtypes

    _check_input(x)
    m, n = x.shape
    add = residual_in is not None
    if add != (residual_out is not None):
        raise ValueError("residual_in and residual_out go together")
    if out.dtype not in (torch.int8, dtypes.fp8):
        raise ValueError(f"out must be int8 or {dtypes.fp8}, got {out.dtype}")
    _check_rows("out", out, x, out.dtype, written=True)
    if add:
        _check_rows("residual_in", residual_in, x)
        _check_rows("residual_out", residual_out, x, written=True)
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
        _row_stride(x),
        *((_row_stride(residual_in),) if add else ()),
        _row_stride(out),
        *((_row_stride(residual_out),) if add else ()),
        m,
        current_stream_arg(x.device),
    )
    if add:
        _launch(
            _layernorm_add_smoothquant_launcher.lazy(*key),
            x.device,
            ptr_arg(x, elem),
            ptr_arg(residual_in, elem),
            ptr_arg(weight, elem),
            ptr_arg(bias, elem),
            ptr_arg(xscale, fp32),
            out_bytes,
            ptr_arg(residual_out, elem),
            ptr_arg(yscale, fp32),
            *tail,
        )
    else:
        _launch(
            _layernorm_smoothquant_launcher.lazy(*key),
            x.device,
            ptr_arg(x, elem),
            ptr_arg(weight, elem),
            ptr_arg(bias, elem),
            ptr_arg(xscale, fp32),
            out_bytes,
            ptr_arg(yscale, fp32),
            *tail,
        )
