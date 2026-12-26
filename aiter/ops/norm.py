# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


import torch
from torch import Tensor

from ..jit.core import ENABLE_CK
from ..jit.utils.chip_info import get_gfx_runtime as get_gfx
from ..jit.utils.torch_guard import torch_compile_guard
from ..utility import dtypes
from .quant import pertoken_quant


def gen_layer_norm_fake_tensors(
    input: Tensor,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    epsilon: float = 1e-5,
    x_bias: Tensor | None = None,
) -> Tensor:
    return torch.empty_like(
        input,
        dtype=input.dtype,
        device=input.device,
    )


# Triton takes rows with unit column stride and no separate input bias.
def _rows(input: Tensor, n: int) -> Tensor:
    rows = input.reshape(-1, n)
    return rows if rows.stride(-1) == 1 else rows.contiguous()


# A caller-provided output that has no such row view (for example a permuted
# 3-D tensor), or is not contiguous when contiguous=True, is written through a
# contiguous temporary; _copy_back then copies it into the caller's tensor.
def _out_rows(out: Tensor, n: int, contiguous: bool = False) -> Tensor:
    if out.is_contiguous() or (
        not contiguous
        and out.dim() == 2
        and out.shape[1] == n
        and out.stride(-1) == 1
        and out.stride(0) >= n
    ):
        return out.view(-1, n)
    return torch.empty((out.numel() // n, n), dtype=out.dtype, device=out.device)


def _copy_back(out: Tensor, rows: Tensor) -> None:
    if rows.data_ptr() != out.data_ptr():
        out.copy_(rows.view(out.shape))


# Match empty_like(input) in the fake, including dense permuted layouts.
def _like_input(input: Tensor, rows: Tensor) -> Tensor:
    y = rows.view(input.shape)
    if input.is_contiguous():
        return y
    out = torch.empty_like(input)
    if out.stride() == y.stride():
        return y
    return out.copy_(y)


# Keep the existing Triton-only mode for builds without CK. The FlyDSL
# kernels use 64-lane waves and have been validated on these two targets.
def _use_flydsl() -> bool:
    return ENABLE_CK and get_gfx() in ("gfx942", "gfx950")


def _check_affine(weight: Tensor | None, bias: Tensor | None) -> None:
    if weight is None or bias is None:
        raise TypeError("LayerNorm requires weight and bias tensors")


# The input bias is the first N elements, broadcast across rows.
def _x_bias_n(x_bias: Tensor | None, n: int) -> Tensor | None:
    return None if x_bias is None else x_bias.reshape(-1)[:n].contiguous()


# Whether the FlyDSL kernels can address a tensor's rows in place.
def _flydsl_addresses(rows: Tensor) -> bool:
    from .flydsl.layernorm import MAX_ROW_STRIDE

    m, n = rows.shape
    return (n <= 1 or rows.stride(1) == 1) and (
        m <= 1 or rows.stride(0) <= MAX_ROW_STRIDE
    )


# A tensor the FlyDSL kernels read, as (numel / N, N) rows: in place when its
# rows are contiguous, as for a row-strided 2-D tensor, and copied otherwise.
def _flydsl_rows(t: Tensor, n: int) -> Tensor:
    # Zero-width rows have no inferred row count. Use the same empty view
    # for all operands so the launcher's shape checks still apply.
    if n == 0:
        return t.view(0, 0)
    # A reshape costs more than the checks of the whole call.
    rows = t if t.dim() == 2 and t.shape[1] == n else t.reshape(-1, n)
    if rows.is_contiguous() or _flydsl_addresses(rows):
        return rows
    return rows.contiguous()


# A tensor the FlyDSL kernels write: in place under the same condition when
# its rows do not overlap, and through a temporary for _copy_back otherwise.
def _flydsl_out_rows(out: Tensor, n: int) -> Tensor:
    if n == 0:
        return out.view(0, 0)
    rows = out.dim() == 2 and out.shape[1] == n
    if out.is_contiguous():
        # A view costs more than the checks of the whole call.
        return out if rows else out.view(-1, n)
    if rows and _flydsl_addresses(out) and (out.shape[0] <= 1 or out.stride(0) >= n):
        return out
    return torch.empty((out.numel() // n, n), dtype=out.dtype, device=out.device)


def _check_same_dtype(input: Tensor, **tensors: Tensor) -> None:
    for name, t in tensors.items():
        if t.dtype != input.dtype:
            raise RuntimeError(
                f"layernorm2d requires {name} dtype to match input dtype "
                f"({input.dtype}), got {t.dtype}"
            )


def _check_dtypes(
    input: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    x_bias: Tensor | None,
    **tensors: Tensor,
) -> None:
    _check_affine(weight, bias)
    if input.dtype not in (torch.float16, torch.bfloat16):
        raise RuntimeError("layernorm2d only support fp16 and bf16 data type")
    if weight.dtype != input.dtype or bias.dtype != input.dtype:
        raise RuntimeError(
            "layernorm2d requires weight/bias dtype to match input dtype "
            f"({input.dtype}), got weight={weight.dtype}, bias={bias.dtype}"
        )
    if x_bias is not None:
        tensors["x_bias"] = x_bias
    _check_same_dtype(input, **tensors)


# A tensor the kernel indexes by the input's rows holds as many elements.
def _check_numel(input: Tensor, **tensors: Tensor) -> None:
    for name, t in tensors.items():
        if t.numel() != input.numel():
            raise ValueError(
                f"{name} must hold the {input.numel()} elements of the input, "
                f"got {tuple(t.shape)}"
            )


def _layer_norm_flydsl(
    input: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    epsilon: float,
    x_bias: Tensor | None,
) -> Tensor:
    _check_dtypes(input, weight, bias, x_bias)
    from .flydsl.layernorm import layernorm_rows

    n = input.shape[-1]
    rows = _flydsl_rows(input, n)
    # Contiguous also for row-strided rows, which are not dense.
    out = torch.empty_like(rows)
    layernorm_rows(
        out,
        rows,
        weight.contiguous(),
        bias.contiguous(),
        epsilon,
        _x_bias_n(x_bias, n),
    )
    # [M, N] input read in place: the contiguous rows are the result, as
    # empty_like(input) is contiguous for it.
    return out if rows is input else _like_input(input, out)


def _layernorm_add_flydsl(
    out: Tensor,
    input: Tensor,
    residual_in: Tensor,
    residual_out: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    epsilon: float,
    x_bias: Tensor | None,
) -> None:
    _check_dtypes(
        input, weight, bias, x_bias, residual_in=residual_in, residual_out=residual_out
    )
    _check_same_dtype(input, out=out)
    from .flydsl.layernorm import layernorm_add_rows

    n = input.shape[-1]
    _check_numel(input, out=out, residual_in=residual_in, residual_out=residual_out)
    y = _flydsl_out_rows(out, n)
    res_out = _flydsl_out_rows(residual_out, n)
    layernorm_add_rows(
        y,
        _flydsl_rows(input, n),
        _flydsl_rows(residual_in, n),
        res_out,
        weight.contiguous(),
        bias.contiguous(),
        epsilon,
        _x_bias_n(x_bias, n),
    )
    _copy_back(out, y)
    _copy_back(residual_out, res_out)


def _check_smoothquant(out: Tensor, xscale: Tensor, yscale: Tensor) -> None:
    if out.dtype not in (torch.int8, dtypes.fp8):
        raise RuntimeError(
            f"layernorm2d smoothquant writes int8 or {dtypes.fp8}, got out {out.dtype}"
        )
    if xscale.dtype != torch.float32 or yscale.dtype != torch.float32:
        raise RuntimeError(
            "layernorm2d smoothquant requires fp32 xscale and yscale, got "
            f"xscale={xscale.dtype}, yscale={yscale.dtype}"
        )


# residual_in and residual_out are None for the interface without the add.
# xscale is None for DynamicQuant, which is SmoothQuant with unit input scales.
def _layernorm_smoothquant_flydsl(
    out: Tensor,
    input: Tensor,
    residual_in: Tensor | None,
    residual_out: Tensor | None,
    xscale: Tensor | None,
    yscale: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    epsilon: float,
    x_bias: Tensor | None,
) -> None:
    add = residual_in is not None
    if xscale is None:
        xscale = torch.ones(input.shape[-1], dtype=torch.float32, device=input.device)
    residuals = (
        {"residual_in": residual_in, "residual_out": residual_out} if add else {}
    )
    _check_dtypes(input, weight, bias, x_bias, **residuals)
    _check_smoothquant(out, xscale, yscale)
    from .flydsl.layernorm import layernorm_smoothquant_rows

    n = input.shape[-1]
    m = input.numel() // n if n else 0
    _check_numel(input, out=out, **residuals)
    if yscale.numel() != m:
        raise ValueError(
            f"yscale must hold one element per row ({m}), got {tuple(yscale.shape)}"
        )
    y = _flydsl_out_rows(out, n)
    if yscale.dim() == 2 and yscale.shape[1] == 1 and yscale.is_contiguous():
        y_scale = yscale
    else:
        y_scale = _out_rows(yscale, 1, contiguous=True)
    res_out = _flydsl_out_rows(residual_out, n) if add else None
    layernorm_smoothquant_rows(
        y,
        _flydsl_rows(input, n),
        xscale.contiguous(),
        y_scale,
        weight.contiguous(),
        bias.contiguous(),
        epsilon,
        _x_bias_n(x_bias, n),
        _flydsl_rows(residual_in, n) if add else None,
        res_out,
    )
    _copy_back(out, y)
    _copy_back(yscale, y_scale)
    if add:
        _copy_back(residual_out, res_out)


def _check_triton_inputs(
    input: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    x_bias: Tensor | None,
    out: Tensor | None,
    residual_in: Tensor | None,
    residual_out: Tensor | None,
    xscale: Tensor | None,
    yscale: Tensor | None,
) -> bool:
    # Targets moving from the native binding keep its affine dtype checks.
    # The existing Triton paths also support fp32 and mixed affine dtypes.
    native_contract = ENABLE_CK and get_gfx() not in ("gfx1250", "gfx1250-strict")
    if native_contract:
        _check_dtypes(input, weight, bias, x_bias)
        if residual_in is not None:
            _check_same_dtype(input, residual_in=residual_in, residual_out=residual_out)
        if out is not None and yscale is None:
            _check_same_dtype(input, out=out)
        if xscale is not None:
            _check_smoothquant(out, xscale, yscale)
    else:
        _check_affine(weight, bias)
    n = input.shape[-1]
    m = input.numel() // n if n else 0
    # The kernels use flat offsets for parameters and one stride per row
    # tensor. Check lengths before handing pointers to Triton.
    params = {"weight": weight, "bias": bias}
    if xscale is not None:
        params["xscale"] = xscale
    for name, t in params.items():
        if t.numel() != n or t.device != input.device:
            raise ValueError(f"{name} must hold {n} elements on {input.device}")
    if x_bias is not None and (
        (native_contract and x_bias.numel() < n) or x_bias.device != input.device
    ):
        raise ValueError(f"x_bias must hold at least {n} elements on {input.device}")
    if yscale is not None and (yscale.numel() != m or yscale.device != input.device):
        raise ValueError(f"yscale must hold {m} elements on {input.device}")
    rows = {} if out is None else {"out": out}
    if residual_in is not None:
        rows.update(residual_in=residual_in, residual_out=residual_out)
    _check_numel(input, **rows)
    if any(t.device != input.device for t in rows.values()):
        raise ValueError("LayerNorm operands must be on the same device")
    return native_contract


def _triton_forward(
    input: Tensor,
    weight: Tensor,
    bias: Tensor,
    epsilon: float,
    x_bias: Tensor | None,
    *,
    out: Tensor | None = None,
    residual_in: Tensor | None = None,
    residual_out: Tensor | None = None,
    xscale: Tensor | None = None,
    yscale: Tensor | None = None,
) -> Tensor | None:
    from .triton.normalization import norm as triton_norm

    native_contract = _check_triton_inputs(
        input, weight, bias, x_bias, out, residual_in, residual_out, xscale, yscale
    )
    if input.numel() == 0:
        return torch.empty_like(input) if out is None else None
    n = input.shape[-1]
    add = residual_in is not None
    # The Triton quantized kernels can load their fp32 intermediate before
    # another wave has stored it. Only the SmoothQuant callers that already
    # used them stay on them; the others quantize the fp32 result here.
    split_quant = yscale is not None and (native_contract or xscale is None)
    if x_bias is not None:
        if native_contract:
            # Add before rounding, as in the native and FlyDSL kernels.
            x = _rows(input, n).float() + _x_bias_n(x_bias, n)
            if add:
                residual_out.copy_((x + _rows(residual_in, n)).view(residual_out.shape))
                x = _rows(residual_out, n)
                add = False
        else:
            # Broadcasting must not expand the row count used to size outputs.
            x = _rows(input + torch.broadcast_to(x_bias, input.shape), n)
    else:
        x = _rows(input, n)
    if split_quant and add:
        residual_out.copy_((x + _rows(residual_in, n)).view(residual_out.shape))
        x = _rows(residual_out, n)
        add = False
    affine = (weight.contiguous(), bias.contiguous(), epsilon)
    with torch.cuda.device(input.device):
        if not add and yscale is None:
            result = triton_norm.layer_norm(x, *affine).to(input.dtype)
            if out is None:
                return _like_input(input, result)
            out.copy_(result.view(out.shape))
            return
        if split_quant:
            with torch.no_grad():
                y, scale = pertoken_quant(
                    triton_norm.layer_norm(x.float(), *affine),
                    x_scale=None if xscale is None else xscale.reshape(-1),
                    quant_dtype=out.dtype,
                )
                out.copy_(y.view(out.shape))
                yscale.copy_(scale.view(yscale.shape))
            return
        y = _out_rows(out, n)
        if add:
            res_in = _rows(residual_in, n)
            res_out = _out_rows(residual_out, n)
        if yscale is None:
            triton_norm.layernorm2d_fwd_with_add(y, x, res_in, res_out, *affine)
        else:
            scale = _out_rows(yscale, 1, contiguous=True)
            if add:
                triton_norm.layernorm2d_fwd_with_add_smoothquant(
                    y, x, res_in, res_out, xscale.contiguous(), scale, *affine
                )
            else:
                triton_norm.layernorm2d_fwd_with_smoothquant(
                    y, x, xscale.contiguous(), scale, *affine
                )
            _copy_back(yscale, scale)
        _copy_back(out, y)
        if add:
            _copy_back(residual_out, res_out)


@torch_compile_guard(gen_fake=gen_layer_norm_fake_tensors)
def layer_norm(
    input: Tensor,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    epsilon: float = 1e-5,
    x_bias: Tensor | None = None,
) -> Tensor:
    if _use_flydsl():
        return _layer_norm_flydsl(input, weight, bias, epsilon, x_bias)
    return _triton_forward(input, weight, bias, epsilon, x_bias)


@torch_compile_guard(gen_fake=gen_layer_norm_fake_tensors)
def layernorm2d_fwd(
    input: Tensor,
    weight: Tensor,
    bias: Tensor,
    epsilon: float = 1e-5,
    x_bias: Tensor | None = None,
) -> Tensor:
    if _use_flydsl():
        return _layer_norm_flydsl(input, weight, bias, epsilon, x_bias)
    return _triton_forward(input, weight, bias, epsilon, x_bias)


@torch_compile_guard(gen_fake=lambda *args, **kwargs: None)
def layernorm2d_fwd_with_add(
    out: Tensor,
    input: Tensor,
    residual_in: Tensor,
    residual_out: Tensor,
    weight: Tensor,
    bias: Tensor,
    epsilon: float,
    x_bias: Tensor | None = None,
) -> None:
    if _use_flydsl():
        return _layernorm_add_flydsl(
            out, input, residual_in, residual_out, weight, bias, epsilon, x_bias
        )
    _triton_forward(
        input,
        weight,
        bias,
        epsilon,
        x_bias,
        out=out,
        residual_in=residual_in,
        residual_out=residual_out,
    )


@torch_compile_guard(gen_fake=lambda *args, **kwargs: None)
def layernorm2d_fwd_with_smoothquant(
    out: Tensor,
    input: Tensor,
    xscale: Tensor,
    yscale: Tensor,
    weight: Tensor,
    bias: Tensor,
    epsilon: float,
    x_bias: Tensor | None = None,
) -> None:
    if _use_flydsl():
        return _layernorm_smoothquant_flydsl(
            out, input, None, None, xscale, yscale, weight, bias, epsilon, x_bias
        )
    _triton_forward(
        input, weight, bias, epsilon, x_bias, out=out, xscale=xscale, yscale=yscale
    )


@torch_compile_guard(gen_fake=lambda *args, **kwargs: None)
def layernorm2d_fwd_with_add_smoothquant(
    out: Tensor,
    input: Tensor,
    residual_in: Tensor,
    residual_out: Tensor,
    xscale: Tensor,
    yscale: Tensor,
    weight: Tensor,
    bias: Tensor,
    epsilon: float,
    x_bias: Tensor | None = None,
) -> None:
    if _use_flydsl():
        return _layernorm_smoothquant_flydsl(
            out,
            input,
            residual_in,
            residual_out,
            xscale,
            yscale,
            weight,
            bias,
            epsilon,
            x_bias,
        )
    _triton_forward(
        input,
        weight,
        bias,
        epsilon,
        x_bias,
        out=out,
        residual_in=residual_in,
        residual_out=residual_out,
        xscale=xscale,
        yscale=yscale,
    )


@torch_compile_guard(gen_fake=lambda *args, **kwargs: None)
def layernorm2d_fwd_with_dynamicquant(
    out: Tensor,
    input: Tensor,
    yscale: Tensor,
    weight: Tensor,
    bias: Tensor,
    epsilon: float,
    x_bias: Tensor | None = None,
) -> None:
    if _use_flydsl():
        return _layernorm_smoothquant_flydsl(
            out, input, None, None, None, yscale, weight, bias, epsilon, x_bias
        )
    _triton_forward(input, weight, bias, epsilon, x_bias, out=out, yscale=yscale)


@torch_compile_guard(gen_fake=lambda *args, **kwargs: None)
def layernorm2d_fwd_with_add_dynamicquant(
    out: Tensor,
    input: Tensor,
    residual_in: Tensor,
    residual_out: Tensor,
    yscale: Tensor,
    weight: Tensor,
    bias: Tensor,
    epsilon: float,
    x_bias: Tensor | None = None,
) -> None:
    if _use_flydsl():
        return _layernorm_smoothquant_flydsl(
            out,
            input,
            residual_in,
            residual_out,
            None,
            yscale,
            weight,
            bias,
            epsilon,
            x_bias,
        )
    _triton_forward(
        input,
        weight,
        bias,
        epsilon,
        x_bias,
        out=out,
        residual_in=residual_in,
        residual_out=residual_out,
        yscale=yscale,
    )


# Keep both the Python names and torch.ops.aiter schemas for older callers.
@torch_compile_guard(gen_fake=gen_layer_norm_fake_tensors)
def layer_norm_ck(
    input: Tensor,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    epsilon: float = 1e-5,
    x_bias: Tensor | None = None,
) -> Tensor:
    return layer_norm(input, weight, bias, epsilon, x_bias)


@torch_compile_guard(gen_fake=gen_layer_norm_fake_tensors)
def layernorm2d_fwd_ck(
    input: Tensor,
    weight: Tensor,
    bias: Tensor,
    epsilon: float = 1e-5,
    x_bias: Tensor | None = None,
) -> Tensor:
    return layernorm2d_fwd(input, weight, bias, epsilon, x_bias)


@torch_compile_guard(gen_fake=lambda *args, **kwargs: None)
def layernorm2d_fwd_with_add_ck(
    out: Tensor,
    input: Tensor,
    residual_in: Tensor,
    residual_out: Tensor,
    weight: Tensor,
    bias: Tensor,
    epsilon: float,
    x_bias: Tensor | None = None,
) -> None:
    layernorm2d_fwd_with_add(
        out, input, residual_in, residual_out, weight, bias, epsilon, x_bias
    )


@torch_compile_guard(gen_fake=lambda *args, **kwargs: None)
def layernorm2d_fwd_with_smoothquant_ck(
    out: Tensor,
    input: Tensor,
    xscale: Tensor,
    yscale: Tensor,
    weight: Tensor,
    bias: Tensor,
    epsilon: float,
    x_bias: Tensor | None = None,
) -> None:
    layernorm2d_fwd_with_smoothquant(
        out, input, xscale, yscale, weight, bias, epsilon, x_bias
    )


@torch_compile_guard(gen_fake=lambda *args, **kwargs: None)
def layernorm2d_fwd_with_add_smoothquant_ck(
    out: Tensor,
    input: Tensor,
    residual_in: Tensor,
    residual_out: Tensor,
    xscale: Tensor,
    yscale: Tensor,
    weight: Tensor,
    bias: Tensor,
    epsilon: float,
    x_bias: Tensor | None = None,
) -> None:
    layernorm2d_fwd_with_add_smoothquant(
        out,
        input,
        residual_in,
        residual_out,
        xscale,
        yscale,
        weight,
        bias,
        epsilon,
        x_bias,
    )
