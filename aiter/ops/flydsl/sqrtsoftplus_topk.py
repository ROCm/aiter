# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``topk_gating(score_func="sqrtsoftplus")`` for the DeepSeek-V4 / V4.1 router
shapes (384 experts top-6, 128 experts top-3) through FlyDSL, bit for bit the HIP
kernel the arch would run:

- gfx950: ``kernels/topk/sqrtsoftplus_topk.py`` (wave64, bf16 logits, fp32 bias),
  taken by default. One wave a row: on MI355X in a CUDA graph a call takes 2.4
  instead of 2.9 us (384 / 6) and 2.0 instead of 2.5 us (128 / 3) at 8..256 rows,
  and is also faster up to 16384 rows.
- gfx1250: ``kernels/topk/sqrtsoftplus_topk_gfx1250.py`` (wave32, 384 / 6 only,
  bf16 or fp32 logits, fp32 or bf16 bias), opt-in with
  ``AITER_FLYDSL_SQRTSOFTPLUS_TOPK=1``; without it gfx1250 keeps the HIP kernel."""

import functools
import os

import torch

from ...jit.utils.chip_info import get_gfx_runtime
from .kernels.tensor_shim import _run_compiled, current_stream_arg
from .kernels.topk.sqrtsoftplus_topk import (
    SQRTSOFTPLUS_TOPK_SHAPES,
    build_sqrtsoftplus_topk_module,
)
from .kernels.topk.topk_launch import _launcher_on

# gfx1250 opt-in, read once at import as the other FlyDSL routing switches.
_GFX1250_OPT_IN = os.environ.get("AITER_FLYDSL_SQRTSOFTPLUS_TOPK", "0") == "1"

_GFX1250_DTYPES = {torch.bfloat16: "bf16", torch.float32: "f32"}


@functools.cache
def _gfx1250_kernel():
    # Imported on first use: the wave32 kernel stays out of other archs' imports,
    # so a failure there cannot take the gfx950 path down with it.
    from .kernels.topk import sqrtsoftplus_topk_gfx1250

    return sqrtsoftplus_topk_gfx1250


def _gfx1250_supported(gating_output, correction_bias, rows, experts, topk) -> bool:
    return (
        (experts, topk) in _gfx1250_kernel().SQRTSOFTPLUS_TOPK_GFX1250_SHAPES
        and gating_output.dtype in _GFX1250_DTYPES
        and correction_bias.dtype in _GFX1250_DTYPES
        # two adjacent experts a lane, read as one access: rows and bias aligned
        # to two elements
        and gating_output.data_ptr() % (2 * gating_output.element_size()) == 0
        and (rows == 1 or gating_output.stride(0) % 2 == 0)
        and correction_bias.data_ptr() % (2 * correction_bias.element_size()) == 0
    )


def sqrtsoftplus_topk_supported(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor | None,
    need_renorm: bool,
    routed_scaling_factor: float,
    score_func: str,
    num_shared_experts: int,
    num_valid_rows: torch.Tensor | None,
) -> bool:
    """Whether this ``topk_gating`` call is the kernel's. Metadata only, nothing is read."""
    arch = get_gfx_runtime()
    if not (arch == "gfx950" or (arch == "gfx1250" and _GFX1250_OPT_IN)):
        return False
    if score_func != "sqrtsoftplus" or num_shared_experts != 0:
        return False
    if type(need_renorm) is not bool or type(routed_scaling_factor) not in (int, float):
        return False
    tensors = (topk_weights, topk_indices, gating_output, correction_bias)
    if any(
        not isinstance(t, torch.Tensor)
        or t.layout != torch.strided
        or t.is_neg()
        or t.is_conj()
        for t in tensors
    ):
        return False
    if not gating_output.is_cuda or any(
        t.device != gating_output.device for t in tensors
    ):
        return False
    if gating_output.dim() != 2 or topk_indices.dim() != 2 or topk_weights.dim() != 2:
        return False
    rows, experts = gating_output.shape
    topk = topk_indices.shape[1]
    if (experts, topk) not in SQRTSOFTPLUS_TOPK_SHAPES:
        return False
    if (
        rows < 1
        or gating_output.stride(1) != 1
        or (rows > 1 and gating_output.stride(0) < experts)
        or correction_bias.shape != (experts,)
        or correction_bias.stride(0) != 1
        or topk_indices.shape[0] != rows
        or topk_weights.shape[0] != rows
        or topk_weights.shape[1] < topk
        or topk_weights.dtype != torch.float32
        or topk_indices.dtype != torch.int32
        or topk_weights.stride(1) != 1
        or topk_indices.stride(1) != 1
        or (rows > 1 and topk_weights.stride(0) != topk_indices.stride(0))
        or (rows > 1 and topk_indices.stride(0) < topk)
        # buffer offsets are 32-bit
        or rows * max(gating_output.stride(0), experts) * gating_output.element_size()
        >= 2**31
        or rows * max(topk_indices.stride(0), topk) * 4 >= 2**31
    ):
        return False
    if num_valid_rows is not None and (
        not isinstance(num_valid_rows, torch.Tensor)
        or num_valid_rows.dtype != torch.int32
        or num_valid_rows.numel() < 1
        or num_valid_rows.device != gating_output.device
        or not num_valid_rows.is_contiguous()
    ):
        return False
    if arch == "gfx1250":
        return _gfx1250_supported(gating_output, correction_bias, rows, experts, topk)
    return (
        gating_output.dtype == torch.bfloat16 and correction_bias.dtype == torch.float32
    )


def sqrtsoftplus_topk(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    need_renorm: bool = True,
    routed_scaling_factor: float = 1.0,
    num_valid_rows: torch.Tensor | None = None,
) -> None:
    """Writes ``topk_weights`` / ``topk_indices`` in place, for a call
    ``sqrtsoftplus_topk_supported`` accepts."""
    device = gating_output.device.index
    if torch._C._cuda_getDevice() != device:
        # The launcher lookup, a first build and the launch all run on the
        # tensors' GPU: FlyDSL loads a build into, and launches on, the current
        # device.
        with torch.cuda.device(device):
            sqrtsoftplus_topk(
                topk_weights,
                topk_indices,
                gating_output,
                correction_bias,
                need_renorm,
                routed_scaling_factor,
                num_valid_rows,
            )
        return
    rows, experts = gating_output.shape
    topk = topk_indices.shape[1]
    if get_gfx_runtime() == "gfx1250":
        launcher = _gfx1250_kernel().build_sqrtsoftplus_topk_gfx1250_module(
            experts,
            topk,
            num_valid_rows is not None,
            bool(need_renorm),
            _GFX1250_DTYPES[gating_output.dtype],
            _GFX1250_DTYPES[correction_bias.dtype],
        )
    else:
        launcher = build_sqrtsoftplus_topk_module(
            experts, topk, num_valid_rows is not None, bool(need_renorm)
        )
    # Unread without a count; any device tensor stands in for the argument.
    nvr = num_valid_rows if num_valid_rows is not None else correction_bias
    # One launcher a GPU: a FlyDSL build is loaded on the GPU that first ran it.
    exe = _launcher_on(launcher, device)
    _run_compiled(
        exe,
        gating_output.data_ptr(),
        correction_bias.data_ptr(),
        topk_weights.data_ptr(),
        topk_indices.data_ptr(),
        nvr.data_ptr(),
        gating_output.stride(0) if rows > 1 else experts,
        topk_indices.stride(0) if rows > 1 else topk,
        # A runtime FP32 argument, as the HIP kernel takes it: any value, -0.0,
        # +-Inf and NaN included, shares one build.
        float(routed_scaling_factor),
        rows,
        current_stream_arg(gating_output.device),
    )
