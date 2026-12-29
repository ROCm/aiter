# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""LayerNorm, per-channel affine and per-token FP8 quantize in one launch (gfx950)."""

import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.kernels_common import per_device_cache
from .kernels.norm_quant import CHUNK, compile_norm_quant_fp8
from .kernels.tensor_shim import _run_compiled

_compile = per_device_cache(compile_norm_quant_fp8)


def norm_quant_fp8(segments, *, eps, add_one=False):
    """FP8 codes ``[rows, D]`` and FP32 scales ``[rows, 1]`` of ``y = bf16(LayerNorm(x) * m
    + add)``, the A operand of the per-token a8w8 GEMMs: ``codes * scales`` is ``y``, with
    ``scales = max |y| / 448`` a row, or ``1 / 448`` where ``y`` is all zeros.

    ``segments``: one or two ``(x, mul, add)``, whose rows follow each other in the output,
    such as the text and the image tokens of a joint block. ``x`` is BF16 ``[.., D]`` with
    ``D`` a multiple of 512, ``mul`` and ``add`` are ``[D]``, all FP32 or all BF16. The
    LayerNorm is over the last dimension and has no affine of its own. ``m`` is ``mul``, or
    ``1 + mul`` in FP32 with ``add_one``. Runs on the current stream of the tensors' device.
    """
    if get_gfx_runtime() != "gfx950":
        raise NotImplementedError(f"needs gfx950, got {get_gfx_runtime()}")
    if len(segments) not in (1, 2):
        raise ValueError(f"needs one or two segments, got {len(segments)}")
    d, device = segments[0][0].shape[-1], segments[0][0].device
    bf16 = segments[0][1].dtype == torch.bfloat16
    vector = torch.bfloat16 if bf16 else torch.float32
    if d <= 0 or d % CHUNK:
        raise ValueError(f"D must be a positive multiple of {CHUNK}, got {d}")
    for x, mul, add in segments:
        for name, tensor, dtype, shape in (
            ("x", x, torch.bfloat16, (*x.shape[:-1], d)),
            ("mul", mul, vector, (d,)),
            ("add", add, vector, (d,)),
        ):
            if (
                tensor.dtype != dtype
                or tensor.shape != shape
                or tensor.device != device
                or not tensor.is_contiguous()
                or tensor.data_ptr() % 4
            ):
                raise ValueError(
                    f"{name} must be a contiguous, 4-byte aligned {dtype} tensor of shape "
                    f"{shape} on {device}, got {tensor.dtype} {tuple(tensor.shape)} on "
                    f"{tensor.device}"
                )
    counts = [x.numel() // d for x, _, _ in segments]
    rows = sum(counts)
    if rows * d >= 2**32:
        raise ValueError(f"the output must be below 4 GiB, got {rows} x {d}")
    codes = torch.empty((rows, d), dtype=torch.float8_e4m3fn, device=device)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=device)
    if rows == 0:
        return codes, scales
    first, last = segments[0], segments[-1]
    with torch.cuda.device(device):
        _run_compiled(
            _compile(d, float(eps), add_one=bool(add_one), bf16_vectors=bf16),
            *(t.data_ptr() for segment in (first, last) for t in segment),
            codes.data_ptr(),
            scales.data_ptr(),
            counts[0],
            rows,
            fx.Stream(torch.cuda.current_stream()),
        )
    return codes, scales
