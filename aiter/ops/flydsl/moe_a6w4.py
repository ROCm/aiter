# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Input quantization of the W4A6 MoE (gfx950): MXFP4 weights x MXFP6 (E2M3) activations.

W4A6 runs on the MXMOE kernels of ``flydsl_mxmoe_g1_a6w4_*`` / ``flydsl_moe2_layout_afp6_wfp4_*``
rows (``fused_moe(..., quant_dtype_a=dtypes.fp6)``). This module quantizes GEMM1's
bf16 input into the packed MXFP6 E2M3 rows those kernels read (see
kernels/moe_a6w4_quant.py); the intermediate between the GEMMs is quantized by GEMM1.
"""

import functools

import torch

from aiter import dtypes
from aiter.aot.flydsl.aot_launch import aot_factory
from aiter.ops.quant import mxfp4_moe_sort_fwd

from .kernels.tensor_shim import _run_compiled, ptr_arg


@aot_factory("moe_a6w4_quant")
@functools.cache
def _get_compiled_quant_rows(K, device, rows_per_thread):
    from .kernels.moe_a6w4_quant import compile_moe_a6w4_quant_rows

    return compile_moe_a6w4_quant_rows(K, rows_per_thread)


def moe_a6w4_quant_rows(x: torch.Tensor):
    """bf16 [R, K] -> (packed codes u8 [R, 3K/4], E8M0 scales [R, K/32])."""
    assert x.dim() == 2 and x.is_contiguous() and x.dtype == dtypes.bf16
    R, K = x.shape
    y = torch.empty((R, K * 3 // 4), dtype=torch.uint8, device=x.device)
    s = torch.empty((R, K // 32), dtype=dtypes.fp8_e8m0, device=x.device)
    _run_compiled(
        # few rows: one row per thread keeps every wave on real data
        _get_compiled_quant_rows.lazy(K, x.device, 8 if R >= 256 else 1),
        ptr_arg(x),
        ptr_arg(y),
        ptr_arg(s),
        R,
        torch.cuda.current_stream(x.device),
    )
    return y, s


def moe_a6w4_quant_moe_sort(
    input: torch.Tensor,
    sorted_ids: torch.Tensor,
    num_valid_ids: torch.Tensor,
    token_num: int,
):
    """The W4A6 counterpart of fused_dynamic_mxfp8_quant_moe_sort for GEMM1's input:
    (packed codes [M, 3N/4] viewed as fp8, sorted + shuffled E8M0 scales)."""
    out, scale_per_token = moe_a6w4_quant_rows(input)
    scale = mxfp4_moe_sort_fwd(
        scale_per_token, sorted_ids, num_valid_ids, token_num, input.shape[1]
    )
    return out.view(dtypes.fp8), scale
