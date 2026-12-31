# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import os
from functools import cache

import torch
from torch import Tensor

from ..jit.core import compile_ops
from ..jit.utils.chip_info import get_gfx_runtime
from ..jit.utils.torch_guard import torch_compile_guard
from ..plugin import route as _route
from .quant import get_dtype_max

_FLYDSL_STANDARD = os.getenv("AITER_FLYDSL_STANDARD_RMSNORM", "1").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)


@cache
def _flydsl_standard_backend():
    """Check the runtime family before importing FlyDSL or inspecting tensors."""
    if get_gfx_runtime() not in ("gfx1250", "gfx1250-strict"):
        return None
    from .flydsl.standard_rmsnorm import standard_rmsnorm

    return standard_rmsnorm


# Non-quantized common shapes use HIP, with the validated gfx1250 BF16 subset
# using FlyDSL by default; opus covers fp32, T5 and the remaining generic cases.
_DTYPE_CODE = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}


# Raw C ABI (ctypes): pointers/dims/stream as int64; validated in the wrappers below.
@compile_ops("module_rmsnorm", fc_name="rms_norm_opus", ffi_type="ctypes")
def _rms_norm_opus_raw(
    out: int,
    input: int,
    weight: int,
    epsilon: float,
    rows: int,
    hidden: int,
    in_s: int,
    is_bf16: int,
    model_sensitive: int,
    gemma: int,
    stream: int,
) -> None: ...


@compile_ops("module_rmsnorm", fc_name="fused_add_rms_norm_opus", ffi_type="ctypes")
def _fused_add_rms_norm_opus_raw(
    input: int,
    residual: int,
    weight: int,
    epsilon: float,
    rows: int,
    hidden: int,
    is_bf16: int,
    model_sensitive: int,
    gemma: int,
    stream: int,
) -> None: ...


@compile_ops("module_rmsnorm", fc_name="add_rms_norm_opus", ffi_type="ctypes")
def _add_rms_norm_opus_raw(
    out: int,
    input: int,
    residual_in: int,
    residual_out: int,
    weight: int,
    epsilon: float,
    rows: int,
    hidden: int,
    in_s: int,
    is_bf16: int,
    model_sensitive: int,
    gemma: int,
    stream: int,
) -> None: ...


def _check(input: Tensor, weight: Tensor, allow_row_stride: bool = False):
    assert (
        input.dtype in _DTYPE_CODE
    ), f"rms_norm_opus: fp16/bf16/fp32 only, got {input.dtype}"
    assert weight.dtype == input.dtype, "rms_norm_opus: weight dtype must match input"
    # allow_row_stride: row-contiguous is enough (kernel takes a row stride); else fully contiguous.
    if allow_row_stride:
        assert input.stride(-1) == 1, "rms_norm_opus: last dim must be contiguous"
    else:
        assert input.is_contiguous(), "rms_norm_opus: contiguous only"
    assert weight.is_contiguous(), "rms_norm_opus: weight must be contiguous"
    assert weight.shape[-1] == input.shape[-1], "rms_norm_opus: weight length != hidden"


def rms_norm_opus(
    out: Tensor,
    input: Tensor,
    weight: Tensor,
    epsilon: float,
    model_sensitive: int = 0,
    gemma_norm: bool = False,
) -> None:
    """out = rmsnorm(input) * (weight [+ 1 if gemma_norm]) (fp32 accumulate)."""
    hidden = input.shape[-1]
    # The kernel takes a row stride, so a 2-D row-strided view (e.g. a torch.split slice)
    # needs no copy; anything else non-contiguous is materialized.
    row_strided_2d = input.dim() == 2 and input.stride(-1) == 1
    if not (input.is_contiguous() or row_strided_2d):
        input = input.contiguous()
    in_s = input.stride(-2) if input.dim() >= 2 else hidden
    _check(input, weight, allow_row_stride=True)
    assert out.dtype == input.dtype and out.is_contiguous(), "rms_norm_opus: bad out"
    rows = input.numel() // hidden
    _rms_norm_opus_raw(
        out.data_ptr(),
        input.data_ptr(),
        weight.data_ptr(),
        float(epsilon),
        rows,
        hidden,
        int(in_s),
        _DTYPE_CODE[input.dtype],
        int(model_sensitive),
        int(gemma_norm),
        torch.cuda.current_stream().cuda_stream,
    )


def fused_add_rms_norm_opus(
    input: Tensor,
    residual: Tensor,
    weight: Tensor,
    epsilon: float,
    model_sensitive: int = 0,
    gemma_norm: bool = False,
) -> None:
    """In place: x = input + residual; residual = x; input = rmsnorm(x) * (weight [+1])."""
    _check(input, weight)
    assert residual.dtype == input.dtype and residual.is_contiguous(), "bad residual"
    assert residual.numel() == input.numel(), "residual shape != input"
    hidden = input.shape[-1]
    rows = input.numel() // hidden
    _fused_add_rms_norm_opus_raw(
        input.data_ptr(),
        residual.data_ptr(),
        weight.data_ptr(),
        float(epsilon),
        rows,
        hidden,
        _DTYPE_CODE[input.dtype],
        int(model_sensitive),
        int(gemma_norm),
        torch.cuda.current_stream().cuda_stream,
    )


# opus mirrors of the public rmsnorm entrypoints (same signatures).
def rmsnorm2d_fwd_opus(
    input: Tensor, weight: Tensor, epsilon: float, use_model_sensitive_rmsnorm: int = 0
) -> Tensor:
    out = torch.empty_like(input)
    rms_norm_opus(out, input, weight, epsilon, use_model_sensitive_rmsnorm)
    return out


def rmsnorm2d_fwd_with_add_opus(
    out: Tensor,
    input: Tensor,
    residual_in: Tensor,
    residual_out: Tensor,
    weight: Tensor,
    epsilon: float,
    use_model_sensitive_rmsnorm: int = 0,
    gemma_norm: bool = False,
) -> None:
    """out = rmsnorm(input + residual_in) * weight; residual_out = input + residual_in.

    Single out-of-place kernel pass (no host staging copies) -- the per-layer residual-add
    path vLLM/SGLang/ATOM call, so staging copies were a ~2x regression.
    """
    hidden = input.shape[-1]
    # kernel takes an input row stride; only a non-unit last-dim stride needs materializing.
    if input.stride(-1) != 1:
        input = input.contiguous()
    in_s = input.stride(-2) if input.dim() >= 2 else hidden
    _check(input, weight, allow_row_stride=True)
    assert (
        out.dtype == input.dtype and out.is_contiguous()
    ), "add_rms_norm_opus: bad out"
    assert (
        residual_in.dtype == input.dtype and residual_out.dtype == input.dtype
    ), "add_rms_norm_opus: residual dtype mismatch"
    assert (
        residual_in.is_contiguous() and residual_out.is_contiguous()
    ), "add_rms_norm_opus: residual must be contiguous"
    rows = input.numel() // hidden
    _add_rms_norm_opus_raw(
        out.data_ptr(),
        input.data_ptr(),
        residual_in.data_ptr(),
        residual_out.data_ptr(),
        weight.data_ptr(),
        float(epsilon),
        rows,
        hidden,
        int(in_s),
        _DTYPE_CODE[input.dtype],
        int(use_model_sensitive_rmsnorm),
        int(gemma_norm),
        torch.cuda.current_stream().cuda_stream,
    )


# Fused rmsnorm + dynamic/smooth quant (int8/fp8). Unused pointers pass 0.
@compile_ops("module_rmsnorm", fc_name="rms_norm_quant_opus", ffi_type="ctypes")
def _rms_norm_quant_opus_raw(
    out: int,
    yscale: int,
    unquant: int,
    input: int,
    weight: int,
    residual: int,
    residual_out: int,
    xscale: int,
    epsilon: float,
    rows: int,
    hidden: int,
    qmax: float,
    in_code: int,
    out_code: int,
    model_sensitive: int,
    stream: int,
) -> None: ...


def _qmax_outcode(out_dtype):
    # qmax from torch (127 / 448 / 240); out_code: 0=int8, 1=fp8.
    assert out_dtype in (
        torch.int8,
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
    ), f"rms_norm_quant_opus: unsupported out dtype {out_dtype}"
    return float(get_dtype_max(out_dtype)), (0 if out_dtype == torch.int8 else 1)


def _quant(
    out,
    input,
    weight,
    yscale,
    xscale,
    residual,
    unquant,
    epsilon,
    model_sensitive,
    residual_out=None,
):
    # residual = residual_in (read); residual_out (write) enables out-of-place add
    # in the kernel -- no host staging copy. In-place when residual_out is None.
    _check(input, weight)
    qmax, out_code = _qmax_outcode(out.dtype)
    hidden = input.shape[-1]
    rows = input.numel() // hidden
    _rms_norm_quant_opus_raw(
        out.data_ptr(),
        yscale.data_ptr(),
        unquant.data_ptr() if unquant is not None else 0,
        input.data_ptr(),
        weight.data_ptr(),
        residual.data_ptr() if residual is not None else 0,
        residual_out.data_ptr() if residual_out is not None else 0,
        xscale.data_ptr() if xscale is not None else 0,
        float(epsilon),
        rows,
        hidden,
        qmax,
        _DTYPE_CODE[input.dtype],
        out_code,
        int(model_sensitive),
        torch.cuda.current_stream().cuda_stream,
    )


def rmsnorm2d_fwd_with_dynamicquant_opus(
    out, input, yscale, weight, epsilon, use_model_sensitive_rmsnorm=0
) -> None:
    _quant(
        out,
        input,
        weight,
        yscale,
        None,
        None,
        None,
        epsilon,
        use_model_sensitive_rmsnorm,
    )


def rmsnorm2d_fwd_with_smoothquant_opus(
    out, input, xscale, yscale, weight, epsilon, use_model_sensitive_rmsnorm=0
) -> None:
    _quant(
        out,
        input,
        weight,
        yscale,
        xscale,
        None,
        None,
        epsilon,
        use_model_sensitive_rmsnorm,
    )


def rmsnorm2d_fwd_with_add_dynamicquant_opus(
    out,
    input,
    residual_in,
    residual_out,
    yscale,
    weight,
    epsilon,
    use_model_sensitive_rmsnorm=0,
) -> None:
    # out-of-place fused add inside the kernel (read residual_in, write residual_out) -- no copy.
    _quant(
        out,
        input,
        weight,
        yscale,
        None,
        residual_in,
        None,
        epsilon,
        use_model_sensitive_rmsnorm,
        residual_out=residual_out,
    )


def rmsnorm2d_fwd_with_add_smoothquant_opus(
    out,
    input,
    residual_in,
    residual_out,
    xscale,
    yscale,
    weight,
    epsilon,
    out_before_quant=None,
    use_model_sensitive_rmsnorm=0,
) -> None:
    # out-of-place fused add inside the kernel (read residual_in, write residual_out) -- no copy.
    _quant(
        out,
        input,
        weight,
        yscale,
        xscale,
        residual_in,
        out_before_quant,
        epsilon,
        use_model_sensitive_rmsnorm,
        residual_out=residual_out,
    )


# opus is ctypes (reads .data_ptr()), so torch.compile must not trace in -- wrap each
# entrypoint as an opaque aiter custom op with a fake impl (as the CK ops were).
@torch_compile_guard(mutates_args=["out"], gen_fake=lambda *a, **k: None)
def rms_norm_cu(
    out: Tensor,
    input: Tensor,
    weight: Tensor,
    epsilon: float,
) -> None:
    """out = rmsnorm(input) * weight (opus; fp16/bf16/fp32)."""
    rms_norm_opus(out, input, weight, epsilon)


@torch_compile_guard(
    mutates_args=["input", "residual_in"], gen_fake=lambda *a, **k: None
)
def fused_add_rms_norm_cu(
    input: Tensor,  # input/out
    residual_in: Tensor,  # residual_in/out
    weight: Tensor,
    epsilon: float,
) -> None:
    """In-place fused add + rmsnorm (opus; fp16/bf16/fp32)."""
    fused_add_rms_norm_opus(input, residual_in, weight, epsilon)


def _rms_norm_fwd_fake(
    input: Tensor,
    weight: Tensor,
    epsilon: float,
    use_model_sensitive_rmsnorm: int = 0,
) -> Tensor:
    return torch.empty_like(input)


def _use_hip_common(
    input: Tensor,
    use_model_sensitive_rmsnorm: int,
    out_itemsize: int = 2,
    hip_model_sensitive: bool = False,
) -> bool:
    # main routed the bf16/fp16, hidden<=8192, non-T5, 2-D case to the hand-tuned HIP
    # module_rmsnorm_quant (add_rmsnorm_quant_kernel); opus handles the rest (fp32, T5 with
    # quant, hidden>8192, non-2-D) that the CK module_rmsnorm used to cover. The validated
    # non-T5 gfx1250 BF16 subset now uses FlyDSL; HIP remains the common-case fallback.
    # ``hip_model_sensitive`` is set by the callers whose HIP kernel has the T5 variant
    # (rmsnorm and add + rmsnorm without quant); the per-token quant paths keep T5 on opus.
    # The group, shuffle and e8m0 quant paths call the HIP quant kernels, which have no T5
    # variant, without the flag.
    # The kernel takes only the row stride, so T5 also needs a unit column stride;
    # opus handles the other layouts.
    # The HIP kernel moves each row in 16-byte vectors and relies on the buffer bounds
    # check to drop the part of the last vector that lies past the row. On gfx1250 that
    # check drops the whole vector, so the last N % 8 elements are never read or written.
    # Elsewhere the check works on 4-byte words and the kernel rounds the row bound up
    # to a whole word, so a row that is not a whole number of words has its last word
    # reach into the next row: element N is read and written with the 16-bit input when
    # N is odd, and up to 3 bytes are written past the row of an 8-bit output when
    # N % 4 != 0. Those widths stay off the HIP kernel too. ``out_itemsize`` is the
    # element size of the kernel's output (2 without quant, 1 for fp8 / int8).
    n = input.shape[-1]
    return (
        (
            use_model_sensitive_rmsnorm == 0
            or (hip_model_sensitive and input.stride(-1) == 1)
        )
        and input.dim() == 2
        and input.element_size() == 2
        and n <= 8192
        and n % 2 == 0
        and n * out_itemsize % 4 == 0
        and (n % 8 == 0 or get_gfx_runtime() not in ("gfx1250", "gfx1250-strict"))
    )


# Routed here rather than on either public spelling or on a backend binding.
# rms_norm and rmsnorm2d_fwd are two public names for one op and both call this
# directly, so this is where the op begins; the HIP and opus choice is made
# below it, so a provider sees the op rather than one backend's share of it.
# Version 2: version 1 was the HIP binding's write-out contract, which is a
# different shape, not an older spelling of this one.
@_route(op="rmsnorm", version=2)
def _rms_norm_fwd_dispatch(
    input, weight, epsilon, use_model_sensitive_rmsnorm
) -> Tensor:
    """RMSNorm over the last axis, returning a new tensor.

    Args:
        input: ``[M, N]`` activation. Read only -- v1 of this op name wrote
            into the caller's input, which is why a v1 kernel is not offered
            a v2 call.
        weight: ``[N]`` scale applied after normalising.
        epsilon: added inside the rsqrt.
        use_model_sensitive_rmsnorm: non-zero selects the model-sensitive
            (T5) variant, which rounds the normalized value to the input dtype
            before the weight multiply.

    Returns a newly allocated tensor shaped and typed like ``input``. A
    provider serving this contract allocates its own output; nothing here is
    written in place. ``rmsnorm_with_add`` is the separate contract for the
    fused residual form.
    """
    # Common 2-D bf16/fp16 shapes use HIP, with the validated gfx1250 BF16
    # subset using FlyDSL unless its temporary rollback switch is disabled.
    # Opus handles generic cases. Both public spellings call this dispatch.
    out = torch.empty_like(input)
    if _use_hip_common(input, use_model_sensitive_rmsnorm, hip_model_sensitive=True):
        if use_model_sensitive_rmsnorm:
            # The HIP kernel reads N weights without checking them; T5 keeps the opus checks.
            _check(input, weight, allow_row_stride=True)
        flydsl_norm = (
            _flydsl_standard_backend()
            if _FLYDSL_STANDARD and use_model_sensitive_rmsnorm == 0
            else None
        )
        if (
            flydsl_norm is not None
            and input.is_cuda
            and 0 < input.size(0) <= 4096
            and input.size(1) in (64, 512, 1024, 4096, 8192)
            and input.dtype == weight.dtype == torch.bfloat16
            and weight.device == input.device
            and weight.shape == (input.size(1),)
            and input.stride(1) == 1
            and input.stride(0) >= input.size(1)
            and weight.is_contiguous()
        ):
            flydsl_norm(out, input, weight, epsilon)
            return out
        # Positional on purpose: these are torch custom ops, and a keyword argument costs
        # about 0.2 us more host time per call.
        rmsnorm(out, input, weight, epsilon, False, use_model_sensitive_rmsnorm != 0)
    else:
        rms_norm_opus(out, input, weight, epsilon, use_model_sensitive_rmsnorm)
    return out


@torch_compile_guard(mutates_args=[], gen_fake=_rms_norm_fwd_fake)
def rms_norm(
    input: Tensor,
    weight: Tensor,
    epsilon: float,
    use_model_sensitive_rmsnorm: int = 0,
) -> Tensor:
    """RMSNorm: validated gfx1250 BF16 shapes use FlyDSL, other common shapes HIP.

    AITER_FLYDSL_STANDARD_RMSNORM=0 temporarily selects HIP for that subset.
    T5 keeps the model-sensitive HIP route; opus covers fp32 and generic shapes.
    """
    return _rms_norm_fwd_dispatch(input, weight, epsilon, use_model_sensitive_rmsnorm)


@torch_compile_guard(mutates_args=[], gen_fake=_rms_norm_fwd_fake)
def rmsnorm2d_fwd(
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    use_model_sensitive_rmsnorm: int = 0,
) -> Tensor:
    return _rms_norm_fwd_dispatch(input, weight, epsilon, use_model_sensitive_rmsnorm)


def _rmsnorm_with_add_fake(*args, **kwargs) -> None:
    """Every result of this op is one of its in-place writes -- ``out`` and
    ``residual_out`` -- so a trace of it produces nothing. The fake is what
    lets `route` register the op, which keeps the plugin's dispatch out of a
    caller's compiled graph."""
    return


@_route(
    op="rmsnorm_with_add",
    version=1,
    fake=_rmsnorm_with_add_fake,
    mutates_args=["out", "residual_out"],
)
@torch_compile_guard(
    mutates_args=["out", "residual_out"], gen_fake=lambda *a, **k: None
)
def rmsnorm2d_fwd_with_add(
    out: Tensor,
    input: Tensor,
    residual_in: Tensor,
    residual_out: Tensor,
    weight: Tensor,
    epsilon: float,
    gemma_norm: bool = False,
    use_model_sensitive_rmsnorm: int = 0,
) -> None:
    """Fused residual add + RMSNorm. Writes ``out`` and ``residual_out``.

    Computes ``residual_out = input + residual_in`` and then normalises THAT
    sum into ``out``. Both are outputs, and the un-normalised sum is one of
    them: the next block needs the running residual, so it has to leave here
    as well as the normalised activation.

    Args:
        out: ``[M, N]`` normalised result. Written, not accumulated.
        input: ``[M, N]`` this block's activation.
        residual_in: ``[M, N]`` incoming residual.
        residual_out: ``[M, N]`` receives ``input + residual_in``. May alias
            ``residual_in``; it may NOT alias ``out``.
        weight: ``[N]`` RMSNorm weight.
        epsilon: added inside the rsqrt.
        gemma_norm: scale by ``1 + weight`` instead of ``weight``.
        use_model_sensitive_rmsnorm: non-zero selects the model-sensitive
            (T5) variant, which normalizes the sum as rounded to the input
            dtype (the values ``residual_out`` holds) and rounds the
            normalized value before the weight multiply.

    Returns nothing. A provider serving this contract owns both writes and
    must leave ``out`` and ``residual_out`` fully written for every row; a
    caller cannot tell a skipped row from a correct one by inspecting the
    return value, because there is none.
    """
    if _use_hip_common(
        input, use_model_sensitive_rmsnorm, hip_model_sensitive=True
    ) and (
        use_model_sensitive_rmsnorm == 0
        # T5 takes the layouts opus takes: contiguous out and residuals
        or (
            out.is_contiguous()
            and residual_in.is_contiguous()
            and residual_out.is_contiguous()
        )
    ):
        if use_model_sensitive_rmsnorm:
            # The HIP kernel checks neither the weight nor the dtypes; T5 keeps the opus checks.
            _check(input, weight, allow_row_stride=True)
            assert (
                out.dtype == residual_in.dtype == residual_out.dtype == input.dtype
            ), "rmsnorm2d_fwd_with_add: out and residual dtypes must match input"
        # Positional on purpose: these are torch custom ops, and a keyword argument costs
        # about 0.2 us more host time per call.
        add_rmsnorm(  # fast HIP module_rmsnorm_quant
            out,
            input,
            residual_in,
            residual_out,
            weight,
            epsilon,
            gemma_norm,
            use_model_sensitive_rmsnorm != 0,
        )
        return
    rmsnorm2d_fwd_with_add_opus(
        out,
        input,
        residual_in,
        residual_out,
        weight,
        epsilon,
        use_model_sensitive_rmsnorm,
        gemma_norm,
    )


def rmsnorm2d_fwd_with_smoothquant(
    out: Tensor,
    input: Tensor,
    xscale: Tensor,
    yscale: Tensor,
    weight: Tensor,
    epsilon: float,
    use_model_sensitive_rmsnorm: int = 0,
) -> None:
    rmsnorm2d_fwd_with_smoothquant_opus(
        out, input, xscale, yscale, weight, epsilon, use_model_sensitive_rmsnorm
    )


def rmsnorm2d_fwd_with_add_smoothquant(
    out: Tensor,
    input: Tensor,
    residual_in: Tensor,
    residual_out: Tensor,
    xscale: Tensor,
    yscale: Tensor,
    weight: Tensor,
    epsilon: float,
    out_before_quant: Tensor | None = None,
    use_model_sensitive_rmsnorm: int = 0,
) -> None:
    rmsnorm2d_fwd_with_add_smoothquant_opus(
        out,
        input,
        residual_in,
        residual_out,
        xscale,
        yscale,
        weight,
        epsilon,
        out_before_quant,
        use_model_sensitive_rmsnorm,
    )


def rmsnorm2d_fwd_with_dynamicquant(
    out: Tensor,
    input: Tensor,
    yscale: Tensor,
    weight: Tensor,
    epsilon: float,
    use_model_sensitive_rmsnorm: int = 0,
    group_size: int = 0,
    shuffle_scale: bool = False,
) -> None:
    # e8m0 (1-byte) block scale is only produced by the HIP module_rmsnorm_quant
    # kernel; the opus dynamicquant backend only emits fp32 per-token scale, so an
    # e8m0 scale must be routed to rmsnorm_quant regardless of group_size.
    is_e8m0 = yscale.element_size() == 1
    if group_size == 0 and not shuffle_scale and not is_e8m0:
        if _use_hip_common(input, use_model_sensitive_rmsnorm, out.element_size()):
            rmsnorm_quant(out, input, yscale, weight, epsilon)  # fast HIP
        else:
            rmsnorm2d_fwd_with_dynamicquant_opus(
                out, input, yscale, weight, epsilon, use_model_sensitive_rmsnorm
            )
    else:
        # grouped / shuffle / e8m0 quant lives in the shared module_rmsnorm_quant (n<=8192).
        assert (
            input.shape[-1] <= 8192
        ), "grouped/shuffle rmsnorm dynamicquant supports hidden<=8192"
        rmsnorm_quant(out, input, yscale, weight, epsilon, group_size, shuffle_scale)


def rmsnorm2d_fwd_with_add_dynamicquant(
    out: Tensor,
    input: Tensor,
    residual_in: Tensor,
    residual_out: Tensor,
    yscale: Tensor,
    weight: Tensor,
    epsilon: float,
    use_model_sensitive_rmsnorm: int = 0,
    group_size: int = 0,
    shuffle_scale: bool = False,
) -> None:
    # e8m0 (1-byte) block scale is only produced by the HIP module_rmsnorm_quant
    # kernel; the opus dynamicquant backend only emits fp32 per-token scale, so an
    # e8m0 scale must be routed to add_rmsnorm_quant regardless of group_size.
    is_e8m0 = yscale.element_size() == 1
    if group_size == 0 and not shuffle_scale and not is_e8m0:
        if _use_hip_common(input, use_model_sensitive_rmsnorm, out.element_size()):
            add_rmsnorm_quant(  # fast HIP
                out, input, residual_in, residual_out, yscale, weight, epsilon
            )
        else:
            rmsnorm2d_fwd_with_add_dynamicquant_opus(
                out,
                input,
                residual_in,
                residual_out,
                yscale,
                weight,
                epsilon,
                use_model_sensitive_rmsnorm,
            )
    else:
        # grouped / shuffle / e8m0 quant lives in the shared module_rmsnorm_quant (n<=8192).
        assert (
            input.shape[-1] <= 8192
        ), "grouped/shuffle rmsnorm add_dynamicquant supports hidden<=8192"
        add_rmsnorm_quant(
            out,
            input,
            residual_in,
            residual_out,
            yscale,
            weight,
            epsilon,
            group_size,
            shuffle_scale,
        )


@compile_ops("module_rmsnorm_quant", develop=True)
def add_rmsnorm_quant(
    out: Tensor,
    input: Tensor,
    residual_in: Tensor,
    residual_out: Tensor,
    scale: Tensor,
    weight: Tensor,
    epsilon: float,
    group_size: int = 0,
    shuffle_scale: bool = False,
    gemma_norm: bool = False,
    scale_layout_m32k4: bool = False,
) -> None: ...


@compile_ops("module_rmsnorm_quant", develop=True)
def add_rmsnorm(
    out: Tensor,
    input: Tensor,
    residual_in: Tensor,
    residual_out: Tensor,
    weight: Tensor,
    epsilon: float,
    gemma_norm: bool = False,
    model_sensitive: bool = False,
) -> None: ...


@compile_ops("module_rmsnorm_quant", develop=True)
def rmsnorm_quant(
    out: Tensor,
    input: Tensor,
    scale: Tensor,
    weight: Tensor,
    epsilon: float,
    group_size: int = 0,
    shuffle_scale: bool = False,
    gemma_norm: bool = False,
    scale_layout_m32k4: bool = False,
) -> None:
    """Fused RMSNorm + quant.

    ``scale_layout_m32k4=True`` (fp8 ``out``, e8m0 ``scale``, ``group_size == 32``)
    writes the scale directly in the gfx1250 MXFP8 ASM GEMM A-scale layout, i.e.
    the bytes of :func:`aiter.ops.shuffle.shuffle_mxfp8fp4_scale`. ``scale`` must
    be a contiguous ``(pad32(M), N // 32)`` byte tensor; the kernel writes the pad
    rows as 0x7F. ``shuffle_scale`` is ignored.
    """


@compile_ops("module_rmsnorm_quant", develop=True)
def rmsnorm(
    out: Tensor,
    input: Tensor,
    weight: Tensor,
    epsilon: float,
    gemma_norm: bool = False,
    model_sensitive: bool = False,
) -> None: ...


@compile_ops("module_rmsnorm_quant", develop=True)
def qkv_a_rmsnorm_fp4(
    q_out: Tensor,
    q_scale: Tensor,
    kv_out: Tensor,
    q_in: Tensor,
    kv_in: Tensor,
    q_weight: Tensor,
    kv_weight: Tensor,
    q_eps: float,
    kv_eps: float,
    gemma_norm: bool = False,
) -> None:
    """DeepSeek MLA q_a + kv_a RMSNorm in one launch on a wave32 GPU.

    q (``1024 < n <= 1536``, ``n % 128 == 0``) leaves as MXFP4 in ``q_out`` (m, n // 2)
    with its e8m0 scale in ``q_scale``, a contiguous ``(pad32(m), n // 32)`` byte tensor
    in the gfx1250 ASM GEMM A-scale layout (pad rows 0x7F). kv (``n <= 512``) leaves as
    bf16 in ``kv_out``; an empty ``kv_in`` skips it. Bit-exact with ``rmsnorm`` followed
    by ``per_1x32_mx_quant_hip(scale_layout_m32k4=True)`` for q and ``rmsnorm`` for kv.
    Inputs and outputs are 2D tensors on the same GPU; weights are contiguous 1D
    bf16 tensors of the matching width. Row pointers and bf16 weights must be
    16-byte aligned, and row strides must fit int32. wave64 GPUs are rejected.
    """


def qkv_a_rmsnorm_fp4_supported(q_dim: int, kv_dim: int) -> bool:
    """Whether ``qkv_a_rmsnorm_fp4`` serves a q width of ``q_dim`` and a kv width
    of ``kv_dim`` (0 for no kv) on this device: the widths its launch accepts
    on the gfx1250 family, the wave32 arch it is built and checked for. Callers
    use this instead of repeating the launch's checks."""
    return (
        get_gfx_runtime() in ("gfx1250", "gfx1250-strict")
        and 1024 < q_dim <= 1536
        and q_dim % 128 == 0
        and (kv_dim == 0 or (0 < kv_dim <= 512 and kv_dim % 8 == 0))
    )
