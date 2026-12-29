"""Dispatch rowwise FP8 quantization with continuous FP32 scales."""

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.rowwise_fp8_quant import build_query_quant
from .kernels.tensor_shim import _run_compiled, current_stream_arg


def try_rowwise_fp8_quant(values, query, scales):
    """Write FP8 rows and one dequantization scale per row."""
    if query.ndim != 2 or not query.size(0):
        return False
    if query.size(1) not in (32, 64, 128):
        return False
    if not query.is_cuda or get_gfx_runtime() != "gfx1250":
        return False
    if values.shape != query.shape or scales.shape != (query.size(0), 1):
        return False
    if (
        query.dtype != torch.bfloat16
        or values.dtype != torch.float8_e4m3fn
        or scales.dtype != torch.float32
    ):
        return False
    if any(
        value.device != query.device or not value.is_contiguous()
        for value in (query, values, scales)
    ):
        return False
    with torch.cuda.device(query.device):
        _run_compiled(
            build_query_quant(query.device.index, query.size(1)),
            query,
            values,
            scales,
            query.size(0),
            current_stream_arg(query.device),
        )
    return True
