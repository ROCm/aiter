# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Group-32 MXFP8 activation quant on gfx1250 (FlyDSL).

``x`` ``[..., K]`` bf16 (``K % 32 == 0``) -> fp8 e4m3 ``[..., K]`` and E8M0
``[..., K / 32]`` (row major): E8M0 = ceil_pow2(max(amax_32, 1e-10) * f32(1 / 448)), E4M3
RNE. Bit for bit ATOM's ``quantize_fp8`` (``blockscale.quantize_fp8_kernel``) and
aiter's ``per_group_quant(group_size=32, quant_dtype=fp8, scale_type=e8m0)`` on
finite inputs. ``aiter.per_group_quant`` routes here on gfx1250 with
``AITER_FLYDSL_MXFP8_ACT_QUANT=1`` (see ``aiter/ops/quant.py``).
"""

import flydsl.expr as fx
import torch

from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.mxfp8_act_quant_gfx1250 import build_mxfp8_act_quant_gfx1250
from .kernels.tensor_shim import _run_compiled

__all__ = [
    "flydsl_mxfp8_act_quant",
    "flydsl_mxfp8_act_quant_eligible",
    "flydsl_mxfp8_act_quant_supported",
]

_SUPPORTED_GFX = ("gfx1250",)
# Values a launch: 2^31 less a margin above the largest block (2^18 values), so
# the kernel's i32 block arithmetic cannot overflow.
MAX_NUMEL = (1 << 31) - (1 << 20)


def launch_config(numel: int) -> tuple[int, int, int]:
    """``(vec, threads, iters)`` of the launch for ``numel`` values (tuned on
    gfx1250)."""
    # 8 values a lane; two lane-strided chunks a block, four once the tensor
    # is past ~8 MB of bf16 (more loads in flight per lane for HBM streaming).
    return 8, 256, 2 if numel < (1 << 22) else 4


def flydsl_mxfp8_act_quant_supported() -> bool:
    """Whether the FlyDSL kernel runs on this GPU (gfx1250: ``v_cvt_scalef32_pk8_fp8_bf16``)."""
    return get_gfx_runtime() in _SUPPORTED_GFX


def flydsl_mxfp8_act_quant_eligible(x: torch.Tensor) -> bool:
    """Whether :func:`flydsl_mxfp8_act_quant` takes ``x`` (a bf16 GPU tensor with a
    last dim a positive multiple of 32 and at most ``MAX_NUMEL`` values) on this GPU."""
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.dim() >= 1
        and x.shape[-1] > 0
        and x.shape[-1] % 32 == 0
        and x.numel() <= MAX_NUMEL
        and flydsl_mxfp8_act_quant_supported()
    )


def flydsl_mxfp8_act_quant(
    x: torch.Tensor,
    out: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Group-32 MXFP8 quant of ``x`` ``[..., K]`` bf16 (``K % 32 == 0``).

    Returns ``(out, scale)``: ``out`` ``[..., K]`` ``dtypes.fp8`` (e4m3) and
    ``scale`` ``[..., K / 32]`` ``float8_e8m0fnu`` (row major). Contiguous
    ``out`` / ``scale`` of those shapes (``scale`` may be ``uint8``) are filled
    in place. A non-contiguous ``x`` is copied first.
    """
    if not flydsl_mxfp8_act_quant_supported():
        raise RuntimeError("flydsl mxfp8_act_quant requires gfx1250")
    if not flydsl_mxfp8_act_quant_eligible(x):
        raise ValueError(
            "mxfp8_act_quant: x must be a bf16 GPU tensor, last dim a positive"
            f" multiple of 32, at most {MAX_NUMEL} values; got {x.dtype}"
            f" {tuple(x.shape)}"
        )
    x = x.contiguous()
    k = x.shape[-1]
    if out is None:
        out = torch.empty(x.shape, dtype=dtypes.fp8, device=x.device)
    elif not (
        out.shape == x.shape
        and out.dtype == dtypes.fp8
        and out.device == x.device
        and out.is_contiguous()
    ):
        raise ValueError("mxfp8_act_quant: out must be contiguous fp8 shaped like x")
    scale_shape = (*x.shape[:-1], k // 32)
    if scale is None:
        scale = torch.empty(scale_shape, dtype=dtypes.fp8_e8m0, device=x.device)
    elif not (
        scale.shape == scale_shape
        and scale.dtype in (dtypes.fp8_e8m0, torch.uint8)
        and scale.device == x.device
        and scale.is_contiguous()
    ):
        raise ValueError(
            "mxfp8_act_quant: scale must be contiguous e8m0/u8 [..., K / 32]"
        )
    numel = x.numel()
    if numel == 0:
        return out, scale
    device = x.device
    with torch.cuda.device(device):
        _run_compiled(
            build_mxfp8_act_quant_gfx1250(*launch_config(numel)),
            x.data_ptr(),
            out.data_ptr(),
            scale.data_ptr(),
            numel,
            fx.Stream(torch.cuda.current_stream(device)),
            # one compiled handle per device (a handle does not launch on another)
            specialization_key=(device.index,),
        )
    return out, scale
