# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.


import torch
from torch import Tensor

from ..jit.core import ENABLE_CK, compile_ops
from ..jit.utils.chip_info import get_gfx_runtime as get_gfx
from ..jit.utils.torch_guard import torch_compile_guard
from ..utility import dtypes


def gen_layer_norm_fake_tensors(
    input: Tensor,
    # normalized_shape: List[int],
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    eps: float = 1e-5,
    x_bias: Tensor | None = None,
) -> Tensor:
    return torch.empty_like(
        input,
        dtype=input.dtype,
        device=input.device,
    )


@compile_ops(
    "module_norm", fc_name="layernorm2d_fwd", gen_fake=gen_layer_norm_fake_tensors
)
def layer_norm_ck(
    input: Tensor,
    # normalized_shape: List[int],
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    epsilon: float = 1e-5,
    x_bias: Tensor | None = None,
) -> Tensor: ...


@compile_ops(
    "module_norm", fc_name="layernorm2d_fwd", gen_fake=gen_layer_norm_fake_tensors
)
def layernorm2d_fwd_ck(
    input: Tensor,
    # normalized_shape: List[int],
    weight: Tensor,
    bias: Tensor,
    epsilon: float = 1e-5,
    x_bias: Tensor | None = None,
) -> Tensor: ...


@compile_ops("module_norm", fc_name="layernorm2d_fwd_with_add")
def layernorm2d_fwd_with_add_ck(
    out: Tensor,
    input: Tensor,
    residual_in: Tensor,
    residual_out: Tensor,
    weight: Tensor,
    bias: Tensor,
    epsilon: float,
    x_bias: Tensor | None = None,
) -> None: ...


@compile_ops("module_norm", fc_name="layernorm2d_fwd_with_smoothquant")
def layernorm2d_fwd_with_smoothquant_ck(
    out: Tensor,
    input: Tensor,
    xscale: Tensor,
    yscale: Tensor,
    weight: Tensor,
    bias: Tensor,
    epsilon: float,
    x_bias: Tensor | None = None,
) -> None: ...


@compile_ops("module_norm", fc_name="layernorm2d_fwd_with_add_smoothquant")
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
) -> None: ...


# The Triton kernels take 2-D rows with unit column stride and have no x_bias
# input; the CK kernels add x_bias to the input and treat any shape as
# (numel / N, N). The FlyDSL backend takes its rows from here without x_bias.
def _rows(input: Tensor, x_bias: Tensor | None) -> Tensor:
    if x_bias is not None:
        input = input + x_bias
    rows = input.reshape(-1, input.shape[-1])
    return rows if rows.stride(-1) == 1 else rows.contiguous()


# A caller-provided output that has no such row view (for example a permuted
# 3-D tensor), or is not contiguous when contiguous=True, is written through a
# contiguous temporary; _copy_back then copies it into the caller's tensor.
def _out_rows(out: Tensor, n: int, contiguous: bool = False) -> Tensor:
    if out.is_contiguous() or (
        not contiguous and out.dim() == 2 and out.stride(-1) == 1
    ):
        return out.view(-1, n)
    return torch.empty((out.numel() // n, n), dtype=out.dtype, device=out.device)


def _copy_back(out: Tensor, rows: Tensor) -> None:
    if rows.data_ptr() != out.data_ptr():
        out.copy_(rows.view(out.shape))


# The registered fake allocates the result with empty_like(input), as the CK
# binding does, which keeps a dense permuted layout; the kernels return
# contiguous rows.
def _like_input(input: Tensor, rows: Tensor) -> Tensor:
    y = rows.view(input.shape)
    if input.is_contiguous():
        return y
    out = torch.empty_like(input)
    if out.stride() == y.stride():
        return y
    return out.copy_(y)


# The Triton fused-add kernels index residual_in and residual_out with the input
# row stride, while the interface takes one stride per tensor, so all three are
# passed as contiguous rows.
def _add_rows(
    input: Tensor, residual_in: Tensor, residual_out: Tensor, x_bias: Tensor | None
) -> tuple[Tensor, Tensor, Tensor]:
    n = input.shape[-1]
    return (
        _rows(input, x_bias).contiguous(),
        residual_in.reshape(-1, n).contiguous(),
        _out_rows(residual_out, n, contiguous=True),
    )


def _use_triton() -> bool:
    return not ENABLE_CK or get_gfx() in ("gfx1250", "gfx1250-strict")


# The FlyDSL kernels are laid out for 64-lane waves and validated on these
# architectures; the others that do not take Triton keep the CK kernels.
_FLYDSL_GFX = ("gfx942", "gfx950")


def _use_flydsl() -> bool:
    return get_gfx() in _FLYDSL_GFX


# The CK binding rejects None for weight / bias; reject it the same way here.
def _check_affine(weight: Tensor | None, bias: Tensor | None) -> None:
    if weight is None or bias is None:
        raise TypeError("LayerNorm requires weight and bias tensors")


# The FlyDSL kernels take [M, N] rows with a row stride per tensor, as the CK
# kernels do, and contiguous [N] parameters. x_bias is its first N elements,
# added to every row in fp32, as the CK kernels do.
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
    # A reshape costs more than the checks of the whole call.
    rows = t if t.dim() == 2 and t.shape[1] == n else t.reshape(-1, n)
    if rows.is_contiguous() or _flydsl_addresses(rows):
        return rows
    return rows.contiguous()


# A tensor the FlyDSL kernels write: in place under the same condition when
# its rows do not overlap, and through a temporary for _copy_back otherwise.
def _flydsl_out_rows(out: Tensor, n: int) -> Tensor:
    rows = out.dim() == 2 and out.shape[1] == n
    if out.is_contiguous():
        # A view costs more than the checks of the whole call.
        return out if rows else out.view(-1, n)
    if rows and _flydsl_addresses(out) and (out.shape[0] <= 1 or out.stride(0) >= n):
        return out
    return torch.empty((out.numel() // n, n), dtype=out.dtype, device=out.device)


# Unsupported and mismatched dtypes raise RuntimeError, as the CK bindings do
# for the input, weight and bias; those read any other tensor as the input
# dtype.
def _check_same_dtype(input: Tensor, **tensors: Tensor) -> None:
    for name, t in tensors.items():
        if t.dtype != input.dtype:
            raise RuntimeError(
                f"layernorm2d requires {name} dtype to match input dtype "
                f"({input.dtype}), got {t.dtype}"
            )


def _check_flydsl_dtypes(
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
    _check_flydsl_dtypes(input, weight, bias, x_bias)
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
    _check_flydsl_dtypes(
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


# residual_in and residual_out are None for the interface without the add.
def _layernorm_smoothquant_flydsl(
    out: Tensor,
    input: Tensor,
    residual_in: Tensor | None,
    residual_out: Tensor | None,
    xscale: Tensor,
    yscale: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    epsilon: float,
    x_bias: Tensor | None,
) -> None:
    add = residual_in is not None
    residuals = (
        {"residual_in": residual_in, "residual_out": residual_out} if add else {}
    )
    _check_flydsl_dtypes(input, weight, bias, x_bias, **residuals)
    # The output and scale dtypes the CK kernels are built for; they write
    # nothing for any other scale dtype.
    if out.dtype not in (torch.int8, dtypes.fp8):
        raise RuntimeError(
            f"layernorm2d smoothquant writes int8 or {dtypes.fp8}, got out {out.dtype}"
        )
    if xscale.dtype != torch.float32 or yscale.dtype != torch.float32:
        raise RuntimeError(
            "layernorm2d smoothquant requires fp32 xscale and yscale, got "
            f"xscale={xscale.dtype}, yscale={yscale.dtype}"
        )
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


@torch_compile_guard(gen_fake=gen_layer_norm_fake_tensors)
def layer_norm(
    input: Tensor,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    epsilon: float = 1e-5,
    x_bias: Tensor | None = None,
) -> Tensor:
    if _use_triton():
        _check_affine(weight, bias)
        from .triton.normalization.norm import layer_norm as layer_norm_triton

        out = layer_norm_triton(_rows(input, x_bias), weight, bias, epsilon)
        return _like_input(input, out)
    if _use_flydsl():
        return _layer_norm_flydsl(input, weight, bias, epsilon, x_bias)
    return layer_norm_ck(input, weight, bias, epsilon, x_bias)


@torch_compile_guard(gen_fake=gen_layer_norm_fake_tensors)
def layernorm2d_fwd(
    input: Tensor,
    weight: Tensor,
    bias: Tensor,
    epsilon: float = 1e-5,
    x_bias: Tensor | None = None,
) -> Tensor:
    if _use_triton():
        _check_affine(weight, bias)
        from .triton.normalization.norm import layer_norm as layer_norm_triton

        out = layer_norm_triton(_rows(input, x_bias), weight, bias, epsilon)
        return _like_input(input, out)
    if _use_flydsl():
        return _layer_norm_flydsl(input, weight, bias, epsilon, x_bias)
    return layernorm2d_fwd_ck(input, weight, bias, epsilon, x_bias)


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
    if _use_triton():
        _check_affine(weight, bias)
        from .triton.normalization.norm import (
            layernorm2d_fwd_with_add as layernorm2d_fwd_with_add_triton,
        )

        x, res_in, res_out = _add_rows(input, residual_in, residual_out, x_bias)
        y = _out_rows(out, input.shape[-1])
        layernorm2d_fwd_with_add_triton(y, x, res_in, res_out, weight, bias, epsilon)
        _copy_back(out, y)
        _copy_back(residual_out, res_out)
        return
    if _use_flydsl():
        _layernorm_add_flydsl(
            out, input, residual_in, residual_out, weight, bias, epsilon, x_bias
        )
        return
    layernorm2d_fwd_with_add_ck(
        out, input, residual_in, residual_out, weight, bias, epsilon, x_bias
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
    if _use_triton():
        _check_affine(weight, bias)
        from .triton.normalization.norm import (
            layernorm2d_fwd_with_smoothquant as layernorm2d_fwd_with_smoothquant_triton,
        )

        y = _out_rows(out, input.shape[-1])
        layernorm2d_fwd_with_smoothquant_triton(
            y,
            _rows(input, x_bias),
            xscale,
            yscale,
            weight,
            bias,
            epsilon,
        )
        _copy_back(out, y)
        return
    if _use_flydsl():
        _layernorm_smoothquant_flydsl(
            out, input, None, None, xscale, yscale, weight, bias, epsilon, x_bias
        )
        return
    layernorm2d_fwd_with_smoothquant_ck(
        out, input, xscale, yscale, weight, bias, epsilon, x_bias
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
    if _use_triton():
        _check_affine(weight, bias)
        from .triton.normalization.norm import (
            layernorm2d_fwd_with_add_smoothquant as layernorm2d_fwd_with_add_smoothquant_triton,
        )

        x, res_in, res_out = _add_rows(input, residual_in, residual_out, x_bias)
        y = _out_rows(out, input.shape[-1])
        layernorm2d_fwd_with_add_smoothquant_triton(
            y,
            x,
            res_in,
            res_out,
            xscale,
            yscale,
            weight,
            bias,
            epsilon,
        )
        _copy_back(out, y)
        _copy_back(residual_out, res_out)
        return
    if _use_flydsl():
        _layernorm_smoothquant_flydsl(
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
        return
    layernorm2d_fwd_with_add_smoothquant_ck(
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
