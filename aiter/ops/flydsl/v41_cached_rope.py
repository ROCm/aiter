"""V4.1 cached forward rotary embedding dispatch."""

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.tensor_shim import _run_compiled, current_stream_arg
from .kernels.v41_cached_rope import build_cached_rope


def try_cached_rope(hidden, positions, cosine, sine):
    """Rotate the last 64 columns when the model's layout is supported."""
    if not hidden.is_cuda or hidden.ndim != 3 or get_gfx_runtime() != "gfx1250":
        return False
    rows, heads, width = hidden.shape
    if not rows or not heads or width < 64 or positions.shape != (rows,):
        return False
    if cosine.ndim != 2 or cosine.shape[1] != 32 or sine.shape != cosine.shape:
        return False
    if positions.dtype != torch.int64 or positions.device != hidden.device or positions.stride(0) != 1:
        return False
    if any(
        tensor.device != hidden.device or tensor.dtype != torch.bfloat16
        or not tensor.is_contiguous()
        for tensor in (hidden, cosine, sine)
    ):
        return False
    with torch.cuda.device(hidden.device):
        _run_compiled(
            build_cached_rope(hidden.device.index, width, heads),
            hidden, positions, cosine, sine, rows, current_stream_arg(hidden.device),
        )
    return True
