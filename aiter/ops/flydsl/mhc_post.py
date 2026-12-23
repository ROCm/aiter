"""Dispatch multi-stream mHC post variants on contiguous gfx1250 tensors."""

from bisect import bisect_left

import torch

from .kernels.tensor_shim import _run_compiled, current_stream_arg
from .kernels.mhc_post import build_post


def try_post(output, hidden, residual, post, combination, *, reduce=False, pre=None, store_nt=-1):
    """Return False when the normal AITER implementation must handle this call."""
    if not hidden.is_cuda or hidden.ndim != 2 or residual.ndim != 3:
        return False
    rows, width = hidden.shape
    streams = residual.size(1)
    if not rows or not width or width % 256 or streams not in (2, 4, 8):
        return False
    if residual.shape != (rows, streams, width):
        return False
    if output.shape != (hidden.shape if reduce else residual.shape):
        return False
    if post.shape != (rows, streams, 1) or combination.shape != (rows, streams, streams):
        return False
    if pre is not None and pre.shape != (rows, streams):
        return False
    mode = "post" if not reduce else ("mean" if pre is None else "weighted")
    post = post.view(rows, streams)
    device = hidden.device
    operands = (hidden, residual, post, combination, post if pre is None else pre)
    checked = operands if pre is not None else operands[:-1]
    # Check each tensor once; retain the original dtype, layout and alias guards.
    for index, tensor in enumerate((output, *checked)):
        dtype = torch.bfloat16 if index < 3 else torch.float32
        if tensor.device != device or not tensor.is_contiguous() or tensor.dtype != dtype:
            return False
        if index and torch._C._overlaps(output, tensor):
            return False
    if mode == "post" and streams == 4 and width == 5120:
        from .mhc_post_main_abi import try_post_main_abi

        if try_post_main_abi(output, hidden, residual, post, combination, store_nt):
            return True
    wide = ((mode == "post" and streams == 4 and rows <= 128 and width % 512 == 0)
            or (mode == "weighted" and streams == 4 and width == 5120 and rows > 64))
    profile = bisect_left((896, 2047, 2304, 4608, 8191, 16384), rows) if mode == "post" and streams == 4 and width == 5120 else -1
    if mode == "post" and streams == 4 and width == 5120 and rows == 256:
        profile = 4
    _run_compiled(
        build_post(mode, device.index, width, streams, wide, profile),
        output,
        *operands,
        rows,
        current_stream_arg(device),
    )
    return True
