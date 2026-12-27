"""Dispatch complete native-contract per-row FP8 quantization on gfx1250."""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.rowwise_fp8_quant import build_query_quant
from .kernels.tensor_shim import _run_compiled, current_stream_arg


@cache
def _null_arguments():
    return flyc.from_c_void_p(fx.Float32, 0), flyc.from_c_void_p(fx.Int32, 0)


def try_rowwise_fp8_quant(values, query, scales):
    """Write E4M3 rows and continuous dequantization scales without allocations."""
    if query.ndim != 2 or not query.size(0):
        return False
    width = query.size(1)
    if (
        width not in (32, 64, 128)
        or not query.is_cuda
        or get_gfx_runtime() != "gfx1250"
    ):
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
        t.device != query.device or not t.is_contiguous()
        for t in (query, values, scales)
    ):
        return False
    rows = query.size(0)
    # Both block sizes retain the identical native computation and GPU ABI.
    threads = 256 if rows >= 65536 else 64
    device = query.device.index
    upper_bound, dynamic_rows = _null_arguments()
    if torch.cuda.current_device() == device:
        _run_compiled(
            build_query_quant(device, width, threads),
            values,
            query,
            scales,
            rows,
            upper_bound,
            dynamic_rows,
            current_stream_arg(device),
        )
    else:
        with torch.cuda.device(device):
            _run_compiled(
                build_query_quant(device, width, threads),
                values,
                query,
                scales,
                rows,
                upper_bound,
                dynamic_rows,
                current_stream_arg(device),
            )
    return True
