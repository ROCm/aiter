"""Dispatch multi-stream mHC post variants on contiguous gfx1250 tensors."""

import torch

from .kernels.tensor_shim import _run_compiled, current_stream_arg
from .kernels.mhc_post import build_post


def try_post(output, hidden, residual, post, combination, *, reduce=False, pre=None):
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
    operands = (hidden, residual, post, combination, post if pre is None else pre)
    if not all(
        tensor.device == hidden.device and tensor.is_contiguous()
        for tensor in (output, *operands)
    ):
        return False
    if any(tensor.dtype != torch.bfloat16 for tensor in (output, hidden, residual)):
        return False
    if any(tensor.dtype != torch.float32 for tensor in operands[2:]):
        return False
    if any(torch._C._overlaps(output, tensor) for tensor in operands):
        return False
    wide = mode == "post" and streams == 4 and rows <= 128 and width % 512 == 0
    _run_compiled(
        build_post(mode, hidden.device.index, width, streams, wide),
        output,
        *operands,
        rows,
        current_stream_arg(hidden.device),
    )
    return True
