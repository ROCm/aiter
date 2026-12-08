# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``silu_and_mul_mxfp8`` on gfx1250 (FlyDSL): ``silu_and_mul`` (optional SwiGLU
clamp) and a group-32 MXFP8 quant of its bf16 result in one launch.

The HIP ``aiter.silu_and_mul_mxfp8`` is gfx950 only; ``aiter.silu_and_mul_mxfp8``
routes here on gfx1250 (see ``aiter/ops/activation.py``). Bit for bit HIP
``silu_and_mul`` followed by ATOM's ``quantize_fp8`` (E8M0 = ceil_pow2(amax /
448), amax floor 1e-10, E4M3 RNE).
"""

import os
import struct

import flydsl.expr as fx
import torch

from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.silu_and_mul_mxfp8_gfx1250 import (
    MAX_D,
    build_silu_and_mul_mxfp8_gfx1250,
)
from .kernels.tensor_shim import _run_compiled

__all__ = ["flydsl_silu_and_mul_mxfp8", "flydsl_silu_and_mul_mxfp8_supported"]

_SUPPORTED_GFX = ("gfx1250",)


def rows_per_block(tokens: int, d: int) -> int:
    """Rows a block: one while the grid is small or rows are wide, more (every
    load of them issued up front) once there are enough rows to keep the GPU
    busy anyway (tuned on gfx1250 at d = 2304).
    ``AITER_FLYDSL_SILU_MUL_MXFP8_ROWS`` (1..8) overrides it."""
    rows = int(os.environ.get("AITER_FLYDSL_SILU_MUL_MXFP8_ROWS", "0"))
    if rows:
        return rows
    if tokens < 1024 or d > 4096:
        return 1
    return 2 if tokens < 8192 else 4


def _bf16(x: float) -> float:
    """``x`` as an f32 rounded to bf16 (RNE), as HIP casts its clamped gate."""
    try:
        (bits,) = struct.unpack("<I", struct.pack("<f", x))
    except OverflowError:  # past the f32 range: HIP's float limit is inf
        return float("inf")
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def flydsl_silu_and_mul_mxfp8_supported() -> bool:
    """Whether the FlyDSL kernel runs on this GPU (gfx1250: ``v_cvt_scalef32_pk8_fp8_bf16``)."""
    return get_gfx_runtime() in _SUPPORTED_GFX


def _check(out: torch.Tensor, input: torch.Tensor, scale: torch.Tensor, limit: float):
    if not flydsl_silu_and_mul_mxfp8_supported():
        raise RuntimeError("flydsl silu_and_mul_mxfp8 requires gfx1250")
    if not limit >= 0.0:
        raise ValueError("silu_and_mul_mxfp8: limit must be >= 0")
    if not (
        input.is_cuda and out.device == input.device and scale.device == input.device
    ):
        raise ValueError("silu_and_mul_mxfp8: tensors must be on one GPU")
    if input.dtype != torch.bfloat16:
        raise ValueError("silu_and_mul_mxfp8: input must be BF16")
    if out.dtype != dtypes.fp8:
        raise ValueError("silu_and_mul_mxfp8: out must be FP8")
    if scale.dtype not in (dtypes.fp8_e8m0, torch.uint8):
        raise ValueError("silu_and_mul_mxfp8: scale dtype must be fp8_e8m0 or u8")
    if input.dim() < 1 or input.shape[-1] == 0 or input.shape[-1] % 64:
        raise ValueError(
            "silu_and_mul_mxfp8: input last dim must be 2 * d with d a multiple of 32"
        )
    if not (input.is_contiguous() and out.is_contiguous() and scale.is_contiguous()):
        raise ValueError("silu_and_mul_mxfp8: tensors must be contiguous")
    d = input.shape[-1] // 2
    tokens = input.numel() // input.shape[-1]
    if out.dim() < 1 or out.shape[-1] != d or out.numel() != tokens * d:
        raise ValueError("silu_and_mul_mxfp8: out must be [..., d]")
    if (
        scale.dim() < 1
        or scale.shape[-1] != d // 32
        or scale.numel() != tokens * (d // 32)
    ):
        raise ValueError("silu_and_mul_mxfp8: scale must be [..., d / 32]")
    if d > MAX_D or tokens >= 1 << 31:
        raise ValueError(
            f"silu_and_mul_mxfp8: d must be at most {MAX_D} and rows below 2^31"
        )
    return d, tokens


def flydsl_silu_and_mul_mxfp8(
    out: torch.Tensor, input: torch.Tensor, scale: torch.Tensor, limit: float = 0.0
) -> None:
    """The ``aiter.silu_and_mul_mxfp8`` contract on gfx1250.

    ``input`` ``[..., 2 * d]`` bf16 (``[gate | up]``, ``d`` a multiple of 32),
    ``out`` ``[..., d]`` fp8 e4m3 and ``scale`` ``[..., d / 32]`` E8M0
    (``float8_e8m0fnu`` or ``uint8``), all contiguous, scales row major.
    ``limit > 0`` clamps the gate to ``<= limit`` and the up half to
    ``[-limit, limit]`` before ``silu(gate) * up``.
    """
    limit = float(limit)
    d, tokens = _check(out, input, scale, limit)
    if tokens == 0:
        return
    device = input.device
    with torch.cuda.device(device):
        _run_compiled(
            build_silu_and_mul_mxfp8_gfx1250(d, rows_per_block(tokens, d), limit > 0.0),
            input.data_ptr(),
            out.data_ptr(),
            scale.data_ptr(),
            tokens,
            _bf16(limit),
            limit,
            fx.Stream(torch.cuda.current_stream(device)),
            # one compiled handle per device (a handle does not launch on another)
            specialization_key=(device.index,),
        )
