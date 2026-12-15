"""Dual RMSNorm for the V4.1 Flash query and KV projections."""

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.tensor_shim import _run_compiled, current_stream_arg
from .kernels.v41_dual_norm import build_dual_norm


def dual_norm(query, key, query_weight, key_weight, eps_q, eps_k, amax_floor):
    """Return MXFP8 query, E8M0 bytes and BF16 key, or None if unsupported."""
    operands = query, key, query_weight, key_weight
    if not query.is_cuda or query.ndim != 2 or get_gfx_runtime() != "gfx1250":
        return None
    rows = query.size(0)
    if not rows or query.size(1) != 1280 or key.shape != (rows, 512):
        return None
    if query_weight.shape != (1280,) or key_weight.shape != (512,):
        return None
    if any(
        value.device != query.device or value.dtype != torch.bfloat16
        or value.stride(-1) != 1
        for value in operands
    ):
        return None
    if any(value.stride(0) < value.size(1) for value in (query, key)):
        return None
    with torch.cuda.device(query.device):
        outputs = (
            torch.empty(query.shape, device=query.device, dtype=torch.float8_e4m3fn),
            torch.empty((rows, 40), device=query.device, dtype=torch.uint8),
            torch.empty(key.shape, device=query.device, dtype=torch.bfloat16),
        )
        _run_compiled(
            build_dual_norm(query.device.index, query.stride(0), key.stride(0)),
            *operands, *outputs, float(eps_q), float(eps_k), float(amax_floor),
            rows, current_stream_arg(query.device),
        )
    return outputs
