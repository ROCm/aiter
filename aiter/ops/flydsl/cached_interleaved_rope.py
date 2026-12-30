"""Cached forward rotary embedding dispatch for interleaved BF16 tails."""

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.tensor_shim import _run_compiled, current_stream_arg


def try_cached_rope(hidden, positions, cosine, sine):
    """Rotate contiguous BF16 rows, leaving invalid positions unchanged.

    This backend helper has no production caller yet. Pitched rows are rejected
    so a caller can select its existing backend without an implicit copy.
    """
    if (
        get_gfx_runtime() not in ("gfx1250", "gfx1250-strict")
        or not hidden.is_cuda
        or hidden.ndim != 3
    ):
        return False
    rows, heads, width = hidden.shape
    if not rows or not heads or positions.shape != (rows,):
        return False
    if cosine.ndim != 2 or sine.shape != cosine.shape:
        return False
    cache_rows, pairs = cosine.shape
    if not cache_rows or not 1 <= pairs <= min(width // 2, 256):
        return False
    if (
        positions.dtype != torch.int64
        or positions.device != hidden.device
        or positions.stride(0) != 1
    ):
        return False
    if any(
        tensor.device != hidden.device
        or tensor.dtype != torch.bfloat16
        or not tensor.is_contiguous()
        for tensor in (hidden, cosine, sine)
    ):
        return False
    from .kernels.cached_interleaved_rope import build_cached_rope

    with torch.cuda.device(hidden.device):
        _run_compiled(
            build_cached_rope(hidden.device.index, width, heads, pairs, cache_rows),
            hidden,
            positions,
            cosine,
            sine,
            rows,
            current_stream_arg(hidden.device),
        )
    return True
