"""Dual RMSNorm for query and KV projections with group-32 query scales."""

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.dual_rmsnorm_mxfp8 import build_dual_norm
from .kernels.tensor_shim import _run_compiled, current_stream_arg


def dual_norm(query, key, query_weight, key_weight, eps_q, eps_k, amax_floor):
    """Return MXFP8 query, E8M0 bytes and BF16 key, or None if unsupported."""
    operands = query, key, query_weight, key_weight
    if not query.is_cuda or query.ndim != 2 or get_gfx_runtime() != "gfx1250":
        return None
    rows, query_width = query.shape
    if not rows or key.ndim != 2 or key.size(0) != rows:
        return None
    key_width = key.size(1)
    if not 32 <= query_width <= 2048 or query_width % 32:
        return None
    if key_width not in (256, 512, 1024, 2048):
        return None
    if query_weight.shape != (query_width,) or key_weight.shape != (key_width,):
        return None
    if any(
        value.device != query.device
        or value.dtype != torch.bfloat16
        or value.stride(-1) != 1
        for value in operands
    ):
        return None
    if any(value.stride(0) < value.size(1) for value in (query, key)):
        return None
    with torch.cuda.device(query.device):
        outputs = (
            torch.empty(query.shape, device=query.device, dtype=torch.float8_e4m3fn),
            torch.empty(
                (rows, query_width // 32), device=query.device, dtype=torch.uint8
            ),
            torch.empty(key.shape, device=query.device, dtype=torch.bfloat16),
        )
        _run_compiled(
            build_dual_norm(
                query.device.index,
                query_width,
                key_width,
                query.stride(0),
                key.stride(0),
                # Two compile regimes, rather than one launcher per row count.
                rows_static=(
                    4096
                    if query_width == 1280 and key_width == 512 and rows >= 4096
                    else 0
                ),
            ),
            *operands,
            *outputs,
            float(eps_q),
            float(eps_k),
            float(amax_floor),
            rows,
            current_stream_arg(query.device),
        )
    return outputs
