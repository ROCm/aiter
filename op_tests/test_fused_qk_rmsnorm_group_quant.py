#!/usr/bin/env python
# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import argparse
import itertools
import time

import pandas as pd
import torch
import torch.nn.functional as F
import torch.profiler as tpf
from torch.autograd import DeviceType

import aiter
from aiter import dtypes, logger
from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.fused_qk_norm_rope_cache_quant import _FUSED_QK_FALLBACK_M
from aiter.ops.rmsnorm import rmsnorm
from aiter.ops.triton.quant.fused_fp8_quant import fused_rms_fp8_group_quant
from aiter.ops.triton.quant.fused_mxfp4_quant import fused_rms_mxfp4_quant
from aiter.test_common import (
    benchmark,
    checkAllclose,
    perftest,
    run_perftest,
)
from aiter.utility import fp4_utils

MI308_BW_MAX_TBPS = 5.3


def kernels_launched(fn, fresh=None, label="", pattern=""):
    # fn's result and the kernels matching pattern it launched. The profiler now and then records no device kernel
    # at all; then the call fresh() returns, the same op on new operands made outside the profile, is profiled again
    # after a short pause, up to 3 times, with a warning each time. A profile with device kernels but not the
    # expected one is taken as it is.
    call = fn
    for attempt in range(4):
        if attempt:
            logger.warning(
                "profile recorded no device kernel, re-profiling %s (attempt %d/4)",
                label,
                attempt + 1,
            )
            call = fresh()
            time.sleep(0.075)
        torch.cuda.synchronize()
        with tpf.profile(activities=[tpf.ProfilerActivity.CUDA]) as prof:
            res = call()
            torch.cuda.synchronize()
        if attempt == 0:
            out = res
        events = prof.key_averages()
        names = [e.key for e in events if pattern in e.key]
        if fresh is None or any(e.device_type == DeviceType.CUDA for e in events):
            break
    return out, names


def _rmsnorm_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), w.float(), eps).to(x.dtype)


def _gemma_rmsnorm_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Gemma-style RMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + w)."""
    xf = x.float()
    variance = xf.pow(2).mean(dim=-1, keepdim=True)
    normed = xf * torch.rsqrt(variance + eps)
    return (normed * (1.0 + w.float())).to(x.dtype)


def _fp4x2_hip_supported_gfx() -> set[str]:
    # Opus fp4 cast path is only implemented for architectures with fp4 builtins.
    return {"gfx950", "gfx1250"}


def _per_token_group_fp8_quant_ref(
    x: torch.Tensor,
    group_size: int,
    dtype_quant: torch.dtype = dtypes.fp8,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    xg = x.view(m, n // group_size, group_size).float()
    dmax = torch.finfo(dtype_quant).max
    x_max = torch.amax(torch.abs(xg), dim=-1, keepdim=True)
    x_max = torch.where(x_max < 1e-10, torch.full_like(x_max, 1e-10), x_max)
    scale = x_max / dmax
    q = torch.clamp(xg / scale, -dmax, dmax).to(dtype_quant).view(m, n)
    return q, scale.squeeze(-1)


def _per_token_group_fp4x2_quant_ref(
    x: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Mirror HIP fp4x2 path: power-of-two scale and e8m0-style exponent storage.
    m, n = x.shape
    xg = x.view(m, n // group_size, group_size).float()
    x_max = torch.amax(torch.abs(xg), dim=-1, keepdim=True)
    x_max = torch.where(x_max < 1e-10, torch.full_like(x_max, 1e-10), x_max)

    x_max_bits = x_max.view(torch.int32)
    x_max_rounded = ((x_max_bits + (1 << 22)) & 0xFF800000).view(torch.float32)
    quant_scale = x_max_rounded * 0.25
    x_scaled = (xg / quant_scale).view(m, n)

    q_fp4x2 = fp4_utils.f32_to_mxfp4(x_scaled)
    scale_exp = ((quant_scale.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    return q_fp4x2, scale_exp.squeeze(-1)


def _to_transposed_scale_layout(scale: torch.Tensor) -> torch.Tensor:
    m, g = scale.shape
    return scale.transpose(0, 1).contiguous().view(m, g)


def _recover_row_major_scale(
    scale: torch.Tensor, transpose_scale: bool
) -> torch.Tensor:
    if not transpose_scale:
        return scale
    m, g = scale.shape
    return scale.view(g, m).transpose(0, 1).contiguous()


def _upcast_group_fp8(
    x_q: torch.Tensor, x_s: torch.Tensor, group_size: int
) -> torch.Tensor:
    m, n = x_q.shape
    return (
        x_q.float().view(m, n // group_size, group_size) * x_s.float().view(m, -1, 1)
    ).view(m, n)


def _upcast_group_fp4x2(
    x_q: torch.Tensor, x_s: torch.Tensor, group_size: int
) -> torch.Tensor:
    m = x_q.shape[0]
    n = x_s.shape[1] * group_size
    packed_cols = n // 2
    x_q_u8 = x_q.view(torch.uint8) if x_q.dtype == dtypes.fp4x2 else x_q
    if x_q_u8.shape[1] < packed_cols:
        raise ValueError(
            f"fp4x2 packed columns insufficient: got {x_q_u8.shape[1]}, need {packed_cols}"
        )
    if x_q_u8.shape[1] != packed_cols:
        x_q_u8 = x_q_u8[:, :packed_cols]
    q_f32 = fp4_utils.mxfp4_to_f32(x_q_u8).view(m, n // group_size, group_size)
    s_f32 = fp4_utils.e8m0_to_f32(x_s).float().view(m, -1, 1)
    return (q_f32 * s_f32).view(m, n)


def run_torch_ref(
    x1: torch.Tensor,
    x1_weight: torch.Tensor,
    x1_epsilon: float,
    x2: torch.Tensor | None,
    x2_weight: torch.Tensor | None,
    x2_epsilon: float | None,
    group_size: int,
    res1: torch.Tensor | None,
    transpose_scale: bool,
    quant_out_dtype: torch.dtype = dtypes.fp8,
    gemma_norm: bool = False,
):
    x1_in = x1 if res1 is None else x1 + res1
    norm_fn = _gemma_rmsnorm_ref if gemma_norm else _rmsnorm_ref
    x1_norm = norm_fn(x1_in, x1_weight, x1_epsilon)
    if quant_out_dtype == dtypes.fp8:
        x1_q, x1_s = _per_token_group_fp8_quant_ref(x1_norm, group_size, dtypes.fp8)
    elif quant_out_dtype == dtypes.fp4x2:
        if transpose_scale:
            raise ValueError(
                "fp4x2 path currently does not support transpose_scale=True"
            )
        x1_q, x1_s = _per_token_group_fp4x2_quant_ref(x1_norm, group_size)
    else:
        raise ValueError(f"Unsupported quant_out_dtype={quant_out_dtype}")

    if transpose_scale and quant_out_dtype == dtypes.fp8:
        x1_s = _to_transposed_scale_layout(x1_s)

    x2_norm = None
    if x2 is not None:
        assert x2_weight is not None
        x2_norm = norm_fn(
            x2, x2_weight, x2_epsilon if x2_epsilon is not None else x1_epsilon
        )
    return (x1_q, x1_s), x1_norm, x2_norm, x1_in


def _tensor_bytes(x: torch.Tensor | None) -> int:
    if x is None:
        return 0
    return x.numel() * x.element_size()


def _calc_io_bytes(
    x1: torch.Tensor,
    x1_weight: torch.Tensor,
    x2: torch.Tensor | None,
    x2_weight: torch.Tensor | None,
    res1: torch.Tensor | None,
    x1_q: torch.Tensor,
    x1_s: torch.Tensor,
    x1_unquantized: torch.Tensor | None,
    x2_out: torch.Tensor | None,
    res_out: torch.Tensor | None,
) -> int:
    return (
        _tensor_bytes(x1)
        + _tensor_bytes(x1_weight)
        + _tensor_bytes(x2)
        + _tensor_bytes(x2_weight)
        + _tensor_bytes(res1)
        + _tensor_bytes(x1_q)
        + _tensor_bytes(x1_s)
        + _tensor_bytes(x1_unquantized)
        + _tensor_bytes(x2_out)
        + _tensor_bytes(res_out)
    )


def _focus_summary_df(df: pd.DataFrame) -> pd.DataFrame:
    # Keep the summary focused on shape + time + bandwidth + error.
    focus_cols = [
        "dtype",
        "quant_type",
        "gfx",
        "token",
        "num_head1",
        "num_head2",
        "head_dim",
        "residual",
        "triton_us",
        "hip_us",
        "uplift",
        "triton_bw_TBps",
        "hip_bw_TBps",
        "triton_error_rate",
        "hip_error_rate",
        "note",
    ]
    return df[[c for c in focus_cols if c in df.columns]]


@perftest()
def run_triton(
    x1: torch.Tensor,
    x1_weight: torch.Tensor,
    x1_epsilon: float,
    x2: torch.Tensor | None,
    x2_weight: torch.Tensor | None,
    x2_epsilon: float | None,
    group_size: int,
    res1: torch.Tensor | None,
    output_unquantized_inp1: bool,
    transpose_scale: bool,
):
    return fused_rms_fp8_group_quant(
        x1,
        x1_weight,
        x1_epsilon,
        x2,
        x2_weight,
        x2_epsilon,
        group_size,
        dtypes.fp8,
        res1,
        output_unquantized_inp1,
        transpose_scale,
    )


@perftest()
def run_triton_fp4(
    x1: torch.Tensor,
    x1_weight: torch.Tensor,
    x1_epsilon: float,
    x2: torch.Tensor | None,
    x2_weight: torch.Tensor | None,
    x2_epsilon: float | None,
    res1: torch.Tensor | None,
    output_unquantized_inp1: bool,
):
    # Triton MXFP4 RMS path uses fixed quant block size 32 and e8m0-like scales.
    return fused_rms_mxfp4_quant(
        x1,
        x1_weight,
        x1_epsilon,
        x2=x2,
        x2_weight=x2_weight,
        x2_epsilon=(x2_epsilon if x2_epsilon is not None else x1_epsilon),
        res1=res1,
        shuffle=False,
        scale_shuffle_padding=False,
        output_unquantized_inp1=output_unquantized_inp1,
    )


@perftest()
def run_hip(
    x1: torch.Tensor,
    x1_weight: torch.Tensor,
    x1_epsilon: float,
    x2: torch.Tensor | None,
    x2_weight: torch.Tensor | None,
    x2_epsilon: float | None,
    group_size: int,
    res1: torch.Tensor | None,
    output_unquantized_inp1: bool,
    transpose_scale: bool,
    quant_out_dtype: torch.dtype,
    gemma_norm: bool = False,
    no_quant: bool = False,
):
    m, n1 = x1.shape
    num_scale_cols = n1 // group_size
    if no_quant:
        x1_q = None
        x1_s = None
    elif quant_out_dtype == dtypes.fp8:
        x1_q = torch.empty((m, n1), dtype=dtypes.fp8, device=x1.device)
        if transpose_scale:
            # Match Triton's transposed-storage convention while keeping the public shape [m, g].
            x1_s = torch.empty(
                (num_scale_cols, m), dtype=torch.float32, device=x1.device
            ).view(m, num_scale_cols)
        else:
            x1_s = torch.empty(
                (m, num_scale_cols), dtype=torch.float32, device=x1.device
            )
    elif quant_out_dtype == dtypes.fp4x2:
        x1_q = torch.empty((m, n1 // 2), dtype=dtypes.fp4x2, device=x1.device)
        x1_s = torch.empty((m, num_scale_cols), dtype=torch.uint8, device=x1.device)
    else:
        raise ValueError(f"Unsupported quant_out_dtype={quant_out_dtype}")
    # In no-quant mode q_out_unquantized is the only x1 output; force-allocate it.
    x1_u = torch.empty_like(x1) if (output_unquantized_inp1 or no_quant) else None
    x2_out = torch.empty_like(x2) if x2 is not None else None
    res_out = torch.empty_like(x1) if res1 is not None else None

    aiter.fused_qk_rmsnorm(
        x1_q,
        x1_s,
        x1,
        x1_weight,
        x1_epsilon,
        x1_u,
        x2_out,
        res_out,
        x2,
        x2_weight,
        x2_epsilon,
        res1,
        gemma_norm,
        aiter.QuantType.per_1x128,
        group_size,
        transpose_scale,
    )
    return (x1_q, x1_s), x1_u, x2_out, res_out


@benchmark()
def test_fused_qk_rmsnorm_group_quant(
    dtype: torch.dtype,
    token: int,
    num_head1: int,
    num_head2: int,
    add_residual: bool,
    head_dim: int = 128,
    group_size: int = 128,
    output_unquantized_inp1: bool = False,
    transpose_scale: bool = True,
    quant_out_dtype: torch.dtype = dtypes.fp8,
    gemma_norm: bool = False,
    no_quant: bool = False,
):
    # No-quant mode only writes q_out_unquantized; force unquantized output and skip Triton.
    if no_quant:
        output_unquantized_inp1 = True
    assert token > 0
    assert num_head1 > 0
    assert num_head2 >= 0
    assert head_dim > 0
    if quant_out_dtype == dtypes.fp4x2:
        if (
            getattr(torch, "float4_e2m1fn_x2", None) is None
            or dtypes.fp4x2 == torch.uint8
        ):
            raise RuntimeError(
                "fp4x2 quant_out_dtype was requested but torch.float4_e2m1fn_x2 is unavailable"
            )
        if transpose_scale:
            raise ValueError(
                "fp4x2 path currently does not support transpose_scale=True"
            )
    quant_out_dtype_name = (
        "fp8"
        if quant_out_dtype == dtypes.fp8
        else ("fp4x2" if quant_out_dtype == dtypes.fp4x2 else str(quant_out_dtype))
    )
    gfx = aiter.get_gfx()

    if quant_out_dtype == dtypes.fp4x2 and gfx not in _fp4x2_hip_supported_gfx():
        note = (
            f"skip: HIP fp4x2 is unsupported on {gfx}; "
            f"supported architectures: {sorted(_fp4x2_hip_supported_gfx())}"
        )
        aiter.logger.warning(
            "[skip] dtype=%s quant_type=%s token=%d num_head1=%d num_head2=%d head_dim=%d "
            "group_size=%d residual=%s | %s",
            dtype,
            quant_out_dtype_name,
            token,
            num_head1,
            num_head2,
            head_dim,
            group_size,
            add_residual,
            note,
        )
        m = token
        n1 = num_head1 * head_dim
        n2 = num_head2 * head_dim
        return {
            "dtype": str(dtype),
            "quant_type": quant_out_dtype_name,
            "quant_out_dtype": quant_out_dtype_name,
            "gfx": gfx,
            "token": token,
            "num_head1": num_head1,
            "num_head2": num_head2,
            "head_dim": head_dim,
            "heads1": num_head1,
            "heads2": num_head2,
            "M": m,
            "N1": n1,
            "N2": n2,
            "residual": add_residual,
            "triton_us": None,
            "hip_us": None,
            "uplift": "N/A",
            "triton_bw_TBps": None,
            "hip_bw_TBps": None,
            "hip_bw_peak_ratio": "N/A",
            "triton_error_rate": None,
            "hip_error_rate": None,
            "triton_mae": None,
            "hip_mae": None,
            "triton_max_abs_err": None,
            "hip_max_abs_err": None,
            "x1_deq_err_rate_triton": None,
            "x1_deq_err_rate_hip": None,
            "x2_err_rate_triton": None,
            "x2_err_rate_hip": None,
            "res_err_rate_triton": None,
            "res_err_rate_hip": None,
            "x1_unq_err_rate_triton": None,
            "x1_unq_err_rate_hip": None,
            "note": note,
        }

    m = token
    n1 = num_head1 * head_dim
    n2 = num_head2 * head_dim

    assert n1 % group_size == 0
    assert n1 % head_dim == 0
    if n2 > 0:
        assert n2 % group_size == 0
        assert n2 % head_dim == 0

    # Build strided x1/x2 by splitting one full tensor, mirroring model flow:
    # q_c, kv_c, _ = torch.split(full, [n1, n2, tail], dim=-1)
    split_tail_dim = head_dim
    if n2 > 0:
        full_qk = (
            torch.randn((m, n1 + n2 + split_tail_dim), dtype=dtype, device="cuda") / 10
        )
        x1, x2, _ = torch.split(full_qk, [n1, n2, split_tail_dim], dim=1)
    else:
        full_q = torch.randn((m, n1 + split_tail_dim), dtype=dtype, device="cuda") / 10
        x1, _ = torch.split(full_q, [n1, split_tail_dim], dim=1)
        x2 = None
    assert x1.stride(1) == 1 and x1.stride(0) >= n1 and not x1.is_contiguous()
    if n2 > 0:
        assert x2 is not None
        assert x2.stride(1) == 1 and x2.stride(0) >= n2 and not x2.is_contiguous()

    x1_weight = (
        torch.randn((num_head1, head_dim), dtype=dtype, device="cuda")
        .reshape(n1)
        .contiguous()
    )
    x2_weight = (
        torch.randn((num_head2, head_dim), dtype=dtype, device="cuda")
        .reshape(n2)
        .contiguous()
        if n2 > 0
        else None
    )
    if add_residual:
        full_res = (
            torch.randn((m, n1 + split_tail_dim), dtype=dtype, device="cuda") / 10
        )
        res1, _ = torch.split(full_res, [n1, split_tail_dim], dim=1)
        assert res1.stride(1) == 1 and res1.stride(0) >= n1 and not res1.is_contiguous()
    else:
        res1 = None

    torch_out = run_torch_ref(
        x1,
        x1_weight,
        1e-6,
        x2,
        x2_weight,
        1e-6 if n2 > 0 else None,
        group_size,
        res1,
        transpose_scale,
        quant_out_dtype,
        gemma_norm=gemma_norm,
    )
    has_triton_fp8 = quant_out_dtype == dtypes.fp8 and not gemma_norm and not no_quant
    has_triton_fp4 = (
        quant_out_dtype == dtypes.fp4x2
        and group_size == 32
        and not transpose_scale
        and not gemma_norm
        and not no_quant
    )
    has_triton = has_triton_fp8 or has_triton_fp4
    if has_triton_fp8:
        triton_out, triton_us = run_triton(
            x1,
            x1_weight,
            1e-6,
            x2,
            x2_weight,
            1e-6 if n2 > 0 else None,
            group_size,
            res1,
            output_unquantized_inp1,
            transpose_scale,
        )
    elif has_triton_fp4:
        triton_out, triton_us = run_triton_fp4(
            x1,
            x1_weight,
            1e-6,
            x2,
            x2_weight,
            1e-6 if n2 > 0 else None,
            res1,
            output_unquantized_inp1,
        )
    else:
        triton_out, triton_us = None, None
        if quant_out_dtype == dtypes.fp4x2:
            aiter.logger.info(
                "[note] fp4x2 Triton baseline skipped (requires group_size=32 and transpose_scale=False)"
            )
    hip_out, hip_us = run_hip(
        x1,
        x1_weight,
        1e-6,
        x2,
        x2_weight,
        1e-6 if n2 > 0 else None,
        group_size,
        res1,
        output_unquantized_inp1,
        transpose_scale,
        quant_out_dtype,
        gemma_norm=gemma_norm,
        no_quant=no_quant,
    )

    (x1_q_torch, x1_s_torch), x1_torch, x2_torch, res_torch = torch_out
    if has_triton:
        (x1_q_triton, x1_s_triton), x1_triton, x2_triton, res_triton = triton_out
    else:
        x1_q_triton = None
        x1_s_triton = None
        x1_triton = None
        x2_triton = None
        res_triton = None
    (x1_q_hip, x1_s_hip), x1_hip, x2_hip, res_hip = hip_out

    triton_error_rate = None
    hip_error_rate = None
    if no_quant:
        # Quant outputs are not produced; only x1_unquantized vs torch reference is meaningful.
        # checkAllclose against x1_torch is performed below in the output_unquantized_inp1 block.
        pass
    else:
        if quant_out_dtype == dtypes.fp8:
            q_atol = 0.05
            q_rtol = 0.05
            x1_deq_torch = _upcast_group_fp8(
                x1_q_torch,
                _recover_row_major_scale(x1_s_torch, transpose_scale),
                group_size,
            )
            x1_deq_hip = _upcast_group_fp8(
                x1_q_hip,
                _recover_row_major_scale(x1_s_hip, transpose_scale),
                group_size,
            )
            x1_deq_triton = (
                _upcast_group_fp8(
                    x1_q_triton,
                    _recover_row_major_scale(x1_s_triton, transpose_scale),
                    group_size,
                )
                if has_triton
                else None
            )
        elif quant_out_dtype == dtypes.fp4x2:
            q_atol = 0.5
            q_rtol = 0.5
            x1_deq_torch = _upcast_group_fp4x2(x1_q_torch, x1_s_torch, group_size)
            x1_deq_hip = _upcast_group_fp4x2(x1_q_hip, x1_s_hip, group_size)
            x1_deq_triton = (
                _upcast_group_fp4x2(x1_q_triton, x1_s_triton, group_size)
                if has_triton
                else None
            )
        else:
            raise ValueError(f"Unsupported quant_out_dtype={quant_out_dtype}")

        if has_triton:
            checkAllclose(
                x1_deq_torch,
                x1_deq_triton,
                rtol=q_rtol,
                atol=q_atol,
                msg=f"check dequantized x1 torch vs triton, m={m}, n1={n1}, n2={n2}",
            )
        checkAllclose(
            x1_deq_torch,
            x1_deq_hip,
            rtol=q_rtol,
            atol=q_atol,
            msg=f"check dequantized x1 torch vs hip, m={m}, n1={n1}, n2={n2}",
        )
        if has_triton:
            checkAllclose(
                x1_deq_triton,
                x1_deq_hip,
                rtol=q_rtol,
                atol=q_atol,
                msg=f"check dequantized x1, m={m}, n1={n1}, n2={n2}",
            )

        hip_error_rate = checkAllclose(
            x1_deq_torch, x1_deq_hip, rtol=q_rtol, atol=q_atol, printLog=False
        )
        if has_triton:
            triton_error_rate = checkAllclose(
                x1_deq_torch, x1_deq_triton, rtol=q_rtol, atol=q_atol, printLog=False
            )

    if x2 is not None:
        if has_triton:
            checkAllclose(
                x2_torch,
                x2_triton,
                rtol=0.02,
                atol=0.02,
                msg=f"check x2 torch vs triton, m={m}, n2={n2}",
            )
        checkAllclose(
            x2_torch,
            x2_hip,
            rtol=0.02,
            atol=0.02,
            msg=f"check x2 torch vs hip, m={m}, n2={n2}",
        )
        if has_triton:
            checkAllclose(
                x2_triton,
                x2_hip,
                rtol=0.02,
                atol=0.02,
                msg=f"check x2, m={m}, n2={n2}",
            )

    if res1 is not None:
        if has_triton:
            checkAllclose(
                res_torch,
                res_triton,
                rtol=0.02,
                atol=0.02,
                msg=f"check residual torch vs triton, m={m}, n1={n1}",
            )
        checkAllclose(
            res_torch,
            res_hip,
            rtol=0.02,
            atol=0.02,
            msg=f"check residual torch vs hip, m={m}, n1={n1}",
        )
        if has_triton:
            checkAllclose(
                res_triton,
                res_hip,
                rtol=0.02,
                atol=0.02,
                msg=f"check residual, m={m}, n1={n1}",
            )

    if output_unquantized_inp1:
        if has_triton:
            checkAllclose(
                x1_torch,
                x1_triton,
                rtol=0.02,
                atol=0.02,
                msg=f"check unquantized x1 torch vs triton, m={m}, n1={n1}",
            )
        checkAllclose(
            x1_torch,
            x1_hip,
            rtol=0.02,
            atol=0.02,
            msg=f"check unquantized x1 torch vs hip, m={m}, n1={n1}",
        )
        if has_triton:
            checkAllclose(
                x1_triton,
                x1_hip,
                rtol=0.02,
                atol=0.02,
                msg=f"check unquantized x1, m={m}, n1={n1}",
            )

    io_bytes = _calc_io_bytes(
        x1=x1,
        x1_weight=x1_weight,
        x2=x2,
        x2_weight=x2_weight,
        res1=res1,
        x1_q=x1_q_hip,
        x1_s=x1_s_hip,
        x1_unquantized=x1_hip,
        x2_out=x2_hip,
        res_out=res_hip,
    )
    hip_bw_tbps = io_bytes / (hip_us * 1e-6) / 1e12
    triton_bw_tbps = io_bytes / (triton_us * 1e-6) / 1e12 if has_triton else None
    uplift = (triton_us / hip_us - 1) if has_triton else None

    info = (
        f"dtype={dtype}, quant_out_dtype={quant_out_dtype_name}, token={token}, "
        f"num_head1={num_head1}, num_head2={num_head2}, "
        f"head_dim={head_dim}, m={m}, n1={n1}, n2={n2}, residual={add_residual}, "
        f"group_size={group_size}, transpose_scale={transpose_scale}"
    )
    if has_triton:
        aiter.logger.info(
            "[result] %s | time(us): triton=%.2f hip=%.2f uplift=%.1f%% | "
            "bw(TB/s): triton=%.3f hip=%.3f hip/mi308_peak=%.1f%% | "
            "err: triton_rate=%.6f hip_rate=%.6f",
            info,
            triton_us,
            hip_us,
            uplift * 100.0,
            triton_bw_tbps,
            hip_bw_tbps,
            (hip_bw_tbps / MI308_BW_MAX_TBPS) * 100.0,
            triton_error_rate,
            hip_error_rate,
        )
    else:
        hip_err_str = "N/A" if hip_error_rate is None else (f"{hip_error_rate:.6f}")
        aiter.logger.info(
            "[result] %s | time(us): hip=%.2f | "
            "bw(TB/s): hip=%.3f hip/mi308_peak=%.1f%% | "
            "err: hip_rate=%s",
            info,
            hip_us,
            hip_bw_tbps,
            (hip_bw_tbps / MI308_BW_MAX_TBPS) * 100.0,
            hip_err_str,
        )

    return {
        "dtype": str(dtype),
        "quant_type": quant_out_dtype_name,
        "gfx": gfx,
        "token": token,
        "num_head1": num_head1,
        "num_head2": num_head2,
        "head_dim": head_dim,
        "residual": add_residual,
        "triton_us": triton_us,
        "hip_us": hip_us,
        "uplift": f"{uplift:.1%}" if uplift is not None else "N/A",
        "triton_bw_TBps": triton_bw_tbps,
        "hip_bw_TBps": hip_bw_tbps,
        "triton_error_rate": triton_error_rate,
        "hip_error_rate": hip_error_rate,
        "note": "",
    }


# fused_qk_rmsnorm() runs qk_row_rmsnorm_kernel for bf16 q / k on these archs when both rows are whole 16-byte
# chunks (n % 8 == 0), k_n <= 512 and q_n <= 4096 (8 chunks per lane of a 64-lane wave), with row strides that are
# multiples of 8 elements and 16-byte aligned pointers; q takes ceil(q_n / 512) chunks per lane. On gfx942 it runs
# only from qk_row_min_m_gfx942(chunks per lane) rows on: QK_ROW_MIN_M_GFX942 rows of a 304-CU MI325X, scaled to the
# device's CU count, and below QK_ROW_SMALL_GFX942_CUS CUs only at QK_ROW_SMALL_GFX942_CQ chunks per lane, at 1 up to
# QK_ROW_SMALL_GFX942_ROWS_PER_CU rows per CU, at 2 below QK_MAIN_MULTI_ROW_M rows and at 4 in between.
# Everything else runs fused_qk_rmsnorm_kernel. From _FUSED_QK_FALLBACK_M rows on, the Python wrapper calls rmsnorm
# twice instead.
# Must match fused_qk_rmsnorm() in csrc/kernels/fused_qk_norm.cu.
QK_ROW_KERNEL_GFX = ("gfx950", "gfx942")
QK_ROW_MIN_M_GFX942 = (1, 1, 1280, 1280, 1280, 1280, 1536, 1792)
QK_ROW_MIN_M_GFX942_CUS = 304
QK_ROW_SMALL_GFX942_CUS = 160
QK_ROW_SMALL_GFX942_CQ = 3
QK_ROW_SMALL_GFX942_ROWS_PER_CU = 16
QK_MAIN_MULTI_ROW_M = 4096


def qk_row_min_m_gfx942(cq, cu_num=None):
    """The smallest m with m * QK_ROW_MIN_M_GFX942_CUS >= QK_ROW_MIN_M_GFX942[cq - 1] * cu_num, by default
    get_cu_num()."""
    cu_num = get_cu_num() if cu_num is None else cu_num
    return -(-QK_ROW_MIN_M_GFX942[cq - 1] * cu_num // QK_ROW_MIN_M_GFX942_CUS)


def qk_kernel_config(dtype, m, q_n, k_n, unaligned=None, gfx=None, cu_num=None):
    """What the no-quant q / k RMSNorm runs: ("split", None) for two rmsnorm launches, ("qk_row", (CQ, 1)) for
    qk_row_rmsnorm_kernel<CQ, 1>, ("fused", None) for fused_qk_rmsnorm_kernel. gfx and cu_num are the device's by
    default."""
    if m >= _FUSED_QK_FALLBACK_M:
        return "split", None
    gfx = get_gfx_runtime() if gfx is None else gfx
    cq = -(-q_n // 512)
    if gfx == "gfx942":
        cu_num = get_cu_num() if cu_num is None else cu_num
        small_rows = QK_ROW_SMALL_GFX942_ROWS_PER_CU * cu_num
    if (
        dtype == dtypes.bf16
        and gfx in QK_ROW_KERNEL_GFX
        and unaligned is None
        and q_n % 8 == 0
        and k_n % 8 == 0
        and k_n <= 512
        and q_n <= 4096
        and (
            gfx != "gfx942"
            or (
                (
                    cu_num >= QK_ROW_SMALL_GFX942_CUS
                    or cq == QK_ROW_SMALL_GFX942_CQ
                    or (cq == 1 and m <= small_rows)
                    or (cq == 2 and m < QK_MAIN_MULTI_ROW_M)
                    or (cq == 4 and small_rows <= m < QK_MAIN_MULTI_ROW_M)
                )
                and m >= qk_row_min_m_gfx942(cq, cu_num)
            )
        )
    ):
        return "qk_row", (-(-q_n // 512), 1)
    return "fused", None


def is_qk_kernel(names, kind, args):
    """Whether the profiled kernel names (demangled or mangled) are the launches qk_kernel_config expects."""
    if kind == "split":
        return len(names) == 2 and not any("qk" in n for n in names)
    if len(names) != 1:
        return False
    if kind == "fused":
        return "fused_qk_rmsnorm_kernel" in names[0]
    demangled = f"qk_row_rmsnorm_kernel<{', '.join(map(str, args))}>"
    mangled = f"21qk_row_rmsnorm_kernelI{''.join(f'Li{a}E' for a in args)}E"
    return demangled in names[0] or mangled in names[0]


@benchmark()
def test_fused_qk_rmsnorm_no_quant(dtype, m, q_n, k_n, layout="merged", unaligned=None):
    """aiter.fused_qk_rmsnorm(quant_type=No) and two rmsnorm calls against torch in fp32, and the kernel the fused
    call runs. layout "merged": q and k are column slices of one [m, q_n + k_n + 64 + q_n] row (3648 wide for
    1536 / 512), as the model passes them; "qkv": of one [m, q_n + k_n + 64] row (2112 wide); "separate": q is its
    own tensor and k the first columns of a [m, k_n + 64] tensor. unaligned breaks the row kernel's alignment gate:
    "q stride" (rows q_n + 4 elements apart), "k offset" (k starts 8 bytes into its buffer) or "2 GiB" (the rows of q
    are 2 GiB apart, so the last row's offset does not fit the row kernel's 31 bits)."""

    def make_qk():
        if layout == "separate":
            q = torch.randn((m, q_n), dtype=dtype, device="cuda")
            k = torch.randn((m, k_n + 64), dtype=dtype, device="cuda")[:, :k_n]
        else:
            width = q_n + k_n + 64 + (q_n if layout == "merged" else 0)
            row = torch.randn((m, width), dtype=dtype, device="cuda")
            q, k = row[:, :q_n], row[:, q_n : q_n + k_n]
        if unaligned == "q stride":
            q = torch.randn((m, q_n + 4), dtype=dtype, device="cuda")[:, :q_n]
        if unaligned == "k offset":
            k = torch.randn(m * k_n + 4, dtype=dtype, device="cuda")[4:].view(m, k_n)
        if unaligned == "2 GiB":
            wide = torch.empty((m, 2**30), dtype=dtype, device="cuda")
            wide[:, :q_n] = torch.randn((m, q_n), dtype=dtype, device="cuda")
            q = wide[:, :q_n]
        return q, k

    q, k = make_qk()
    q_w = torch.randn(q_n, dtype=dtype, device="cuda")
    k_w = torch.randn(k_n, dtype=dtype, device="cuda")
    eps = 1e-6
    ref = (
        F.rms_norm(q.float(), (q_n,), q_w.float(), eps),
        F.rms_norm(k.float(), (k_n,), k_w.float(), eps),
    )
    label = (
        f"fused_qk_rmsnorm no quant {dtype} ({m}, {q_n} / {k_n}) {layout}"
        f"{f' {unaligned}' if unaligned else ''}"
    )

    # NaN-filled outputs, as the model's preallocated buffers: an element a kernel leaves unwritten fails the check
    def outputs():
        return (
            torch.full((m, q_n), float("nan"), dtype=dtype, device="cuda"),
            torch.full((m, k_n), float("nan"), dtype=dtype, device="cuda"),
        )

    def fused(q, k, q_out, k_out):
        aiter.fused_qk_rmsnorm(
            q_out_quantized=q_out,
            q=q,
            q_weight=q_w,
            q_epsilon=eps,
            k_out=k_out,
            k=k,
            k_weight=k_w,
            k_epsilon=eps,
            quant_type=aiter.QuantType.No,
        )
        return q_out, k_out

    def rmsnorm_x2(q, k, q_out, k_out):
        rmsnorm(q_out, q, q_w, eps)
        rmsnorm(k_out, k, k_w, eps)
        return q_out, k_out

    kind, args = qk_kernel_config(dtype, m, q_n, k_n, unaligned)
    nbytes = (2 * m * (q_n + k_n) + q_n + k_n) * q.element_size()
    ret = {
        "gfx": get_gfx_runtime(),
        "kernel": kind if args is None else f"qk_row {args[0]}",
    }
    for name, fn in {"fused": fused, "rmsnorm_x2": rmsnorm_x2}.items():
        q_out, k_out = outputs()
        # run_perftest times on copies of the arguments' whole storage; the 2 GiB case has 4 GiB of it
        out, us = run_perftest(
            fn, q, k, q_out, k_out, num_rotate_args=1 if unaligned == "2 GiB" else 0
        )
        err = max(
            checkAllclose(r, o.float(), msg=f"{label} {name} {which}")
            for r, o, which in zip(ref, out, "qk")
        )
        # checkAllclose only logs an out-of-tolerance result; every element must be within tolerance
        assert err == 0, f"{label} {name}: {err:.2%} of the elements out of tolerance"
        ret[f"{name} us"] = us
        ret[f"{name} TFLOPS"] = m * (4 * (q_n + k_n) + 6) / us / 1e6
        ret[f"{name} TB/s"] = nbytes / us / 1e6
        ret[f"{name} err"] = err

    def fresh():
        q2, k2 = make_qk()
        return lambda: fused(q2, k2, *outputs())

    _, names = kernels_launched(
        lambda: fused(q, k, *outputs()), fresh, label=label, pattern="rmsnorm"
    )
    assert is_qk_kernel(
        names, kind, args
    ), f"{label}: expected {kind}{'' if args is None else list(args)}, got {names}"
    return ret


def test_fused_qk_rmsnorm_no_quant_inplace(dtype, m, q_n, k_n):
    """q_out is q and k_out is k, both column slices of one [m, q_n + k_n + 64 + q_n] row. Every row is read whole
    before it is written, so the call gives the out-of-place results bit for bit and leaves the rest of the row
    untouched; it runs the same kernel as the out-of-place call."""
    eps = 1e-6
    q_w = torch.randn(q_n, dtype=dtype, device="cuda")
    k_w = torch.randn(k_n, dtype=dtype, device="cuda")
    label = f"fused_qk_rmsnorm no quant in place {dtype} ({m}, {q_n} / {k_n})"

    def call(q, k, q_out, k_out):
        aiter.fused_qk_rmsnorm(
            q_out_quantized=q_out,
            q=q,
            q_weight=q_w,
            q_epsilon=eps,
            k_out=k_out,
            k=k,
            k_weight=k_w,
            k_epsilon=eps,
            quant_type=aiter.QuantType.No,
        )

    def make_row():
        return torch.randn((m, q_n + k_n + 64 + q_n), dtype=dtype, device="cuda")

    def slices(row):
        return row[:, :q_n], row[:, q_n : q_n + k_n]

    row = make_row()
    before = row.clone()
    q0, k0 = slices(before)
    apart = (torch.empty_like(q0), torch.empty_like(k0))
    call(q0, k0, *apart)

    def fresh():
        q2, k2 = slices(make_row())
        return lambda: call(q2, k2, q2, k2)

    q, k = slices(row)
    _, names = kernels_launched(
        lambda: call(q, k, q, k), fresh, label=label, pattern="rmsnorm"
    )
    kind, args = qk_kernel_config(dtype, m, q_n, k_n)
    assert is_qk_kernel(
        names, kind, args
    ), f"{label}: expected {kind}{'' if args is None else list(args)}, got {names}"
    for name, n, out, ref_in, w, sep in (
        ("q", q_n, q, q0, q_w, apart[0]),
        ("k", k_n, k, k0, k_w, apart[1]),
    ):
        ref = F.rms_norm(ref_in.float(), (n,), w.float(), eps)
        err = checkAllclose(ref, out.float(), msg=f"{label} {name}")
        assert err == 0, f"{label} {name}: {err:.2%} of the elements out of tolerance"
        assert torch.equal(
            out, sep
        ), f"{label} {name}: differs from the out-of-place result"
    assert torch.equal(
        row[:, q_n + k_n :], before[:, q_n + k_n :]
    ), f"{label}: the columns after k changed"


def test_fused_qk_rmsnorm_no_quant_special(dtype, q_n=1536, k_n=512):
    """Rows of zeros, with +inf, -inf or NaN, of the largest finite magnitudes, and of subnormals: the fused call
    gives NaN and inf where the fp32 reference does and close values elsewhere. (A row with an inf gets NaN at the
    inf and 0 elsewhere; a row whose squares overflow fp32 gets 0; subnormal inputs count as 0 in the kernels, which
    is within the tolerance of what the reference gives.)"""
    eps = 1e-6
    fi = torch.finfo(dtype)

    def rows(n):
        x = torch.randn((8, n), dtype=dtype, device="cuda")
        x[0] = 0
        x[1, n // 3] = float("inf")
        x[2, n - 1] = float("-inf")
        x[3, 0] = float("nan")
        x[4] = torch.where(x[4] > 0, 0.5 * fi.max, -0.5 * fi.max)
        x[5] = torch.where(x[5] > 0, 0.5 * fi.tiny, -0.5 * fi.tiny)
        return x

    q, k = rows(q_n), rows(k_n)
    # weights near 1: a row of the largest magnitudes times its weight must stay finite
    q_w = (1 + 0.1 * torch.rand(q_n, device="cuda") - 0.2).to(dtype)
    k_w = (1 + 0.1 * torch.rand(k_n, device="cuda") - 0.2).to(dtype)
    q_out = torch.full_like(q, float("nan"))
    k_out = torch.full_like(k, float("nan"))
    aiter.fused_qk_rmsnorm(
        q_out_quantized=q_out,
        q=q,
        q_weight=q_w,
        q_epsilon=eps,
        k_out=k_out,
        k=k,
        k_weight=k_w,
        k_epsilon=eps,
        quant_type=aiter.QuantType.No,
    )
    for name, x, w, out in (("q", q, q_w, q_out), ("k", k, k_w, k_out)):
        n = x.shape[1]
        ref = F.rms_norm(x.float(), (n,), w.float(), eps)
        label = f"fused_qk_rmsnorm no quant special values {dtype} {name}"
        for r in range(x.shape[0]):
            o, e = out[r].float(), ref[r]
            assert torch.equal(
                torch.isnan(o), torch.isnan(e)
            ), f"{label} row {r}: NaN in other places"
            assert torch.equal(
                torch.isinf(o), torch.isinf(e)
            ), f"{label} row {r}: inf in other places"
            ok = torch.isfinite(e)
            assert torch.allclose(
                o[ok], e[ok], rtol=1e-2, atol=1e-2
            ), f"{label} row {r}: values differ"


def test_fused_qk_rmsnorm_no_quant_refuses_stepped_rows(m=4, q_n=1024, k_n=512):
    """The kernels address element c of row r at r * stride(0) + c. A view with every second element of each row does
    not match that, so the call raises and writes nothing, for q, k and both outputs."""
    shapes = {"q": q_n, "k": k_n, "q_out": q_n, "k_out": k_n}
    q_w = torch.ones(q_n, dtype=dtypes.bf16, device="cuda")
    k_w = torch.ones(k_n, dtype=dtypes.bf16, device="cuda")
    for stepped in shapes:
        bufs, views = {}, {}
        for name, n in shapes.items():
            step = 2 if name == stepped else 1
            bufs[name] = torch.full((m, step * n), 77, dtype=dtypes.bf16, device="cuda")
            views[name] = bufs[name][:, ::step]
        try:
            aiter.fused_qk_rmsnorm(
                q_out_quantized=views["q_out"],
                q=views["q"],
                q_weight=q_w,
                k_out=views["k_out"],
                k=views["k"],
                k_weight=k_w,
                k_epsilon=1e-6,
            )
        except RuntimeError as exc:
            assert "adjacent elements" in str(exc), exc
        else:
            raise AssertionError(f"[stepped row] fused_qk_rmsnorm, {stepped}: accepted")
        torch.cuda.synchronize()
        for name in ("q_out", "k_out"):
            assert bool((bufs[name] == 77).all()), f"{stepped} stepped: wrote {name}"


def test_fused_qk_rmsnorm_no_quant_repeat(dtype, m, q_n, k_n, runs=5):
    """One large input, several runs into fresh NaN-filled outputs: every run gives the first run's result bit for
    bit, and that result matches the fp32 reference. A kernel whose store data is overwritten before the store has
    read it gives results that change from run to run at large m."""
    eps = 1e-6
    row = torch.randn((m, q_n + k_n + 64 + q_n), dtype=dtype, device="cuda")
    q, k = row[:, :q_n], row[:, q_n : q_n + k_n]
    q_w = torch.randn(q_n, dtype=dtype, device="cuda")
    k_w = torch.randn(k_n, dtype=dtype, device="cuda")
    label = f"fused_qk_rmsnorm no quant repeated {dtype} ({m}, {q_n} / {k_n})"
    first = None
    for run in range(runs):
        q_out = torch.full((m, q_n), float("nan"), dtype=dtype, device="cuda")
        k_out = torch.full((m, k_n), float("nan"), dtype=dtype, device="cuda")
        aiter.fused_qk_rmsnorm(
            q_out_quantized=q_out,
            q=q,
            q_weight=q_w,
            q_epsilon=eps,
            k_out=k_out,
            k=k,
            k_weight=k_w,
            k_epsilon=eps,
            quant_type=aiter.QuantType.No,
        )
        if first is None:
            first = (q_out, k_out)
            for name, x, w, out in (("q", q, q_w, q_out), ("k", k, k_w, k_out)):
                ref = F.rms_norm(x.float(), (x.shape[1],), w.float(), eps)
                err = checkAllclose(ref, out.float(), msg=f"{label} {name}")
                assert (
                    err == 0
                ), f"{label} {name}: {err:.2%} of the elements out of tolerance"
        else:
            for name, a, b in (("q", first[0], q_out), ("k", first[1], k_out)):
                bad = (a != b).any(dim=1).sum().item()
                assert (
                    bad == 0
                ), f"{label} {name}: run {run} differs from run 0 in {bad} rows"


if __name__ == "__main__":
    l_dtype = ["bf16"]
    l_quant_type = ["fp8"]
    # Auto-include fp4x2 on architectures that support it (e.g. gfx950 / mi355).
    _gfx = aiter.get_gfx()
    _fp4x2_available = (
        _gfx in _fp4x2_hip_supported_gfx()
        and getattr(torch, "float4_e2m1fn_x2", None) is not None
        and dtypes.fp4x2 != torch.uint8
    )
    if _fp4x2_available:
        l_quant_type = ["fp8", "fp4x2"]
    # DeepSeekV2 MLA realistic default:
    # q_lora_rank ~= 1536 (12 * 128), kv_lora_rank ~= 512 (4 * 128), usually n1 > n2.
    l_token = [32, 256, 8192, 16384]
    l_num_head1 = [12]
    l_num_head2 = [4]
    l_head_dim = [128]
    l_residual = [0, 1]

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description=(
            "Compare HIP fused_qk_rmsnorm_group_quant against Triton baselines.\n"
            "On gfx950/gfx1250 both fp8 and fp4x2 are tested by default.\n"
            "Use --quant_out_dtype to override."
        ),
    )
    parser.add_argument(
        "-d",
        "--dtype",
        type=str,
        choices=["fp16", "bf16"],
        nargs="*",
        default=None,
        help="Data type(s). e.g. -d bf16 or -d bf16 fp16",
    )
    parser.add_argument(
        "--quant_out_dtype",
        type=str,
        choices=["fp8", "fp4x2"],
        nargs="*",
        default=None,
        help=(
            "Quant output dtype(s). Overrides auto-detected defaults. "
            "fp8 enables Triton fused_rms_fp8_group_quant baseline; "
            "fp4x2 enables Triton fused_rms_mxfp4_quant baseline only when "
            "group_size=32 and transpose_scale=False."
        ),
    )
    parser.add_argument(
        "-t",
        "--token",
        type=int,
        nargs="*",
        default=None,
        help="Token count(s), equivalent to M.",
    )
    parser.add_argument(
        "--num_head1",
        type=int,
        nargs="*",
        default=None,
        help="Head count(s) for x1.",
    )
    parser.add_argument(
        "--num_head2",
        type=int,
        nargs="*",
        default=None,
        help="Head count(s) for x2 (0 means no second input).",
    )
    parser.add_argument(
        "--head_dim",
        type=int,
        nargs="*",
        default=None,
        help="Head dimension(s). Final hidden size will be num_head * head_dim.",
    )
    parser.add_argument(
        "--broad_sweep",
        action="store_true",
        help="Expand the default head/residual test matrix for broader stress/perf sweep "
        "(num_head1=[1,12,56], num_head2=[0,1,4], residual=[0,1]).",
    )
    parser.add_argument(
        "-m",
        "--m",
        type=int,
        nargs="*",
        default=None,
        help="[legacy] Alias of --token.",
    )
    parser.add_argument(
        "-n1",
        "--n1",
        type=int,
        nargs="*",
        default=None,
        help="[legacy] x1 hidden size. Will be converted to num_head1 by head_dim.",
    )
    parser.add_argument(
        "-n2",
        "--n2",
        type=int,
        nargs="*",
        default=None,
        help="[legacy] x2 hidden size (0 means no second input). Will be converted by head_dim.",
    )
    parser.add_argument(
        "--residual",
        type=int,
        nargs="*",
        default=None,
        choices=[0, 1],
        help="Whether to include residual input, 0 or 1",
    )
    parser.add_argument("--group_size", type=int, default=128)
    parser.add_argument("--output_unquantized_inp1", action="store_true")
    parser.add_argument("--transpose_scale", action="store_true")
    parser.add_argument(
        "--gemma_norm",
        action="store_true",
        help="Test gemma-style RMSNorm: x * rsqrt(mean(x^2)+eps) * (1+w) instead of standard * w.",
    )
    parser.add_argument(
        "--no_quant",
        action="store_true",
        help=(
            "Also exercise the no-quant path (q_out_scale=None): kernel only does RMSNorm "
            "and writes q_out_unquantized. Adds the no_quant=True axis alongside no_quant=False."
        ),
    )
    args = parser.parse_args()

    if args.dtype is not None:
        l_dtype = args.dtype
    if args.quant_out_dtype is not None:
        l_quant_type = args.quant_out_dtype
    if args.broad_sweep:
        l_num_head1 = [1, 12, 56]
        l_num_head2 = [0, 1, 4]
        l_residual = [0, 1]
    if args.head_dim is not None:
        l_head_dim = args.head_dim
    token_override = args.token if args.token is not None else args.m
    if token_override is not None:
        l_token = token_override
    has_legacy_hidden = args.n1 is not None or args.n2 is not None
    has_head_count = args.num_head1 is not None or args.num_head2 is not None
    if has_legacy_hidden and has_head_count:
        raise ValueError(
            "Use either --num_head1/--num_head2 or legacy -n1/-n2, not both."
        )
    if has_legacy_hidden:
        if args.n1 is None or args.n2 is None:
            raise ValueError("Legacy shape mode requires both -n1 and -n2.")
        if len(l_head_dim) != 1:
            raise ValueError("Legacy shape mode requires exactly one --head_dim value.")
        hd = l_head_dim[0]
        if hd <= 0:
            raise ValueError("--head_dim must be > 0")
        for n in args.n1:
            if n <= 0 or n % hd != 0:
                raise ValueError(
                    f"n1={n} must be positive and divisible by head_dim={hd}"
                )
        for n in args.n2:
            if n < 0 or (n > 0 and n % hd != 0):
                raise ValueError(f"n2={n} must be 0 or divisible by head_dim={hd}")
        l_num_head1 = [n // hd for n in args.n1]
        l_num_head2 = [n // hd for n in args.n2]
    else:
        if args.num_head1 is not None:
            l_num_head1 = args.num_head1
        if args.num_head2 is not None:
            l_num_head2 = args.num_head2

    if any(t <= 0 for t in l_token):
        raise ValueError("token must be > 0")
    if any(hd <= 0 for hd in l_head_dim):
        raise ValueError("head_dim must be > 0")
    if any(nh <= 0 for nh in l_num_head1):
        raise ValueError("num_head1 must be > 0")
    if any(nh < 0 for nh in l_num_head2):
        raise ValueError("num_head2 must be >= 0")
    if args.transpose_scale and "fp4x2" in l_quant_type:
        raise ValueError("fp4x2 path currently does not support --transpose_scale")
    if "fp4x2" in l_quant_type and (
        getattr(torch, "float4_e2m1fn_x2", None) is None or dtypes.fp4x2 == torch.uint8
    ):
        raise RuntimeError(
            "Requested --quant_out_dtype fp4x2 but torch.float4_e2m1fn_x2 is unavailable"
        )

    if args.residual is not None:
        l_residual = args.residual

    # When --no_quant, exercise both the quant and the no-quant code paths.
    l_no_quant = [False, True] if args.no_quant else [False]

    df = []
    for dtype in [dtypes.d_dtypes[k] for k in l_dtype]:
        for quant_out_dtype_name in l_quant_type:
            quant_out_dtype = (
                dtypes.fp8 if quant_out_dtype_name == "fp8" else dtypes.fp4x2
            )
            for head_dim in l_head_dim:
                for token in l_token:
                    for num_head1 in l_num_head1:
                        for num_head2 in l_num_head2:
                            for add_residual in l_residual:
                                for no_quant in l_no_quant:
                                    # Skip redundant fp4x2/no_quant pairs: no-quant ignores quant dtype.
                                    if no_quant and quant_out_dtype_name == "fp4x2":
                                        continue
                                    row = test_fused_qk_rmsnorm_group_quant(
                                        dtype=dtype,
                                        token=token,
                                        num_head1=num_head1,
                                        num_head2=num_head2,
                                        add_residual=bool(add_residual),
                                        head_dim=head_dim,
                                        group_size=args.group_size,
                                        output_unquantized_inp1=args.output_unquantized_inp1,
                                        transpose_scale=args.transpose_scale,
                                        quant_out_dtype=quant_out_dtype,
                                        gemma_norm=args.gemma_norm,
                                        no_quant=no_quant,
                                    )
                                    df.append(row)

    df = pd.DataFrame(df)
    focus_df = _focus_summary_df(df)
    aiter.logger.info(
        "fused_qk_rmsnorm_group_quant summary (time/err/bw, markdown):\n%s",
        focus_df.to_markdown(index=False),
    )

    # No-quant q / k RMSNorm (fused_qk_rmsnorm with quant_type=No): the model's sizes and layouts, the widest rows
    # the row kernel serves, rows that are not whole 128-byte lines, and the calls that stay on the other kernels
    # (fp16, k_n or q_n over the limit, an alignment the row kernel does not take, the wrapper's two-call range).
    rows = [
        test_fused_qk_rmsnorm_no_quant(dtype, m, q_n, k_n, layout)
        for dtype, (q_n, k_n), m, layout in itertools.product(
            (dtypes.bf16, dtypes.fp16),
            ((1536, 512), (4096, 512), (512, 64), (1528, 504)),
            (1, 16, 64, 256, 1024, 4096),
            ("merged", "qkv", "separate"),
        )
        if layout == "merged" or (m in (1, 64, 1024) and (q_n, k_n) == (1536, 512))
    ]
    rows += [
        test_fused_qk_rmsnorm_no_quant(dtypes.bf16, m, q_n, k_n)
        for m, (q_n, k_n) in itertools.product(
            (16, _FUSED_QK_FALLBACK_M - 1), ((1536, 520), (4104, 512))
        )
    ]
    rows += [
        test_fused_qk_rmsnorm_no_quant(dtypes.bf16, 16, 1536, 512, "separate", u)
        for u in ("q stride", "k offset")
    ]
    # the copy of the gfx942 rule on both sides of the 160-CU split, on any device: below it 3 chunks per lane run
    # the row kernel from the same scaled bound (670 rows on 159 CUs, 674 on 160), and 1, 2 and 4 only in their M
    # ranges
    for cu_num, q_n, m, kind in (
        (159, 1536, 669, "fused"),
        (159, 1536, 670, "qk_row"),
        (160, 1536, 673, "fused"),
        (160, 1536, 674, "qk_row"),
        (159, 512, 16383, "fused"),
        (160, 512, 1, "qk_row"),
        (159, 2048, 16383, "fused"),
        (160, 2048, 674, "qk_row"),
        (159, 4096, 16383, "fused"),
        (160, 4096, 943, "fused"),
        (160, 4096, 944, "qk_row"),
    ):
        got = qk_kernel_config(dtypes.bf16, m, q_n, 512, gfx="gfx942", cu_num=cu_num)
        assert got[0] == kind, (cu_num, q_n, m, got)
    # both sides of each edge of those M ranges at 80, 159 and 160 CUs: 1 chunk per lane up to 16 rows per CU, 2
    # below 4096 rows, 4 from 16 rows per CU to below 4096; from 160 CUs on, all of them run the row kernel
    for cu_num in (80, 159, 160):
        rpc = 16 * cu_num
        for q_n, m, small_kind in (
            (512, rpc, "qk_row"),
            (512, rpc + 1, "fused"),
            (1024, 4095, "qk_row"),
            (1024, 4096, "fused"),
            (2048, rpc - 1, "fused"),
            (2048, rpc, "qk_row"),
            (2048, rpc + 1, "qk_row"),
            (2048, 4095, "qk_row"),
            (2048, 4096, "fused"),
        ):
            kind = small_kind if cu_num < 160 else "qk_row"
            got = qk_kernel_config(
                dtypes.bf16, m, q_n, 512, gfx="gfx942", cu_num=cu_num
            )
            assert got[0] == kind, (cu_num, q_n, m, got)
    if get_gfx_runtime() == "gfx942":
        # gfx942 runs the row kernel only from a row count that depends on q's width: every width at the last row
        # count below its bound (fused_qk_rmsnorm_kernel) and at the bound (the row kernel), widest row of each
        # chunk count and its narrowest, with the widest and a narrow k; below 160 CUs every width but 3 chunks
        # per lane stays on fused_qk_rmsnorm_kernel at both
        rows += [
            test_fused_qk_rmsnorm_no_quant(dtypes.bf16, m, q_n, k_n)
            for cq, rows_mi325x in enumerate(QK_ROW_MIN_M_GFX942, 1)
            if rows_mi325x > 1
            for m in (qk_row_min_m_gfx942(cq) - 1, qk_row_min_m_gfx942(cq))
            for q_n, k_n in ((512 * cq, 512), (512 * (cq - 1) + 8, 64))
        ]
        # 1 and 2 chunks per lane: the row kernel at every row count from 160 CUs on, below 160 CUs at 1 row but not
        # at 4096
        rows += [
            test_fused_qk_rmsnorm_no_quant(dtypes.bf16, m, q_n, 512)
            for q_n in (512, 1024)
            for m in (1, 4096)
        ]
        if get_cu_num() < QK_ROW_SMALL_GFX942_CUS:
            # below 160 CUs, both sides of each edge of the M ranges of 1, 2 and 4 chunks per lane
            rpc = QK_ROW_SMALL_GFX942_ROWS_PER_CU * get_cu_num()
            rows += [
                test_fused_qk_rmsnorm_no_quant(dtypes.bf16, m, q_n, 512)
                for q_n, m in (
                    (512, rpc),
                    (512, rpc + 1),
                    (1024, QK_MAIN_MULTI_ROW_M - 1),
                    (1024, QK_MAIN_MULTI_ROW_M),
                    (2048, rpc - 1),
                    (2048, rpc),
                    (2048, QK_MAIN_MULTI_ROW_M - 1),
                    (2048, QK_MAIN_MULTI_ROW_M),
                )
            ]
    rows.append(
        test_fused_qk_rmsnorm_no_quant(dtypes.bf16, 2, 1536, 512, "separate", "2 GiB")
    )
    rows += [
        test_fused_qk_rmsnorm_no_quant(
            dtypes.bf16, _FUSED_QK_FALLBACK_M + dm, 1536, 512
        )
        for dm in (-1, 0)
    ]
    aiter.logger.info(
        "fused_qk_rmsnorm no-quant summary (markdown):\n%s",
        pd.DataFrame(rows).to_markdown(index=False),
    )
    for dtype, m, (q_n, k_n) in itertools.product(
        (dtypes.bf16, dtypes.fp16), (1, 64, 4096), ((1536, 512), (4096, 512))
    ):
        test_fused_qk_rmsnorm_no_quant_inplace(dtype, m, q_n, k_n)
    test_fused_qk_rmsnorm_no_quant_refuses_stepped_rows()
    for dtype in (dtypes.bf16, dtypes.fp16):
        test_fused_qk_rmsnorm_no_quant_special(dtype)
    if get_gfx_runtime() == "gfx942":
        # the special rows above are 8 rows of 1536 / 512, which gfx942 gives to fused_qk_rmsnorm_kernel when 8 is
        # below its bound for that width: the same rows at 512 / 512, which it runs on the row kernel at 8 rows
        assert qk_kernel_config(dtypes.bf16, 8, 512, 512)[0] == "qk_row"
        test_fused_qk_rmsnorm_no_quant_special(dtypes.bf16, 512, 512)
    for dtype, (m, q_n, k_n) in itertools.product(
        (dtypes.bf16, dtypes.fp16), ((8192, 1536, 512), (4096, 4096, 512))
    ):
        test_fused_qk_rmsnorm_no_quant_repeat(dtype, m, q_n, k_n)
