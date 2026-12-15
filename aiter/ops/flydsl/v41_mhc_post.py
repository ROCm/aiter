"""Dispatch the V4.1 mHC post variants on contiguous gfx1250 tensors."""

import torch

from .kernels.tensor_shim import _run_compiled, current_stream_arg
from .kernels.v41_mhc_post import build_post


def try_post(output, hidden, residual, post, combination, *, reduce=False, pre=None):
    """Return False when the normal AITER implementation must handle this call."""
    rows = hidden.size(0)
    if not rows or hidden.shape != (rows, 5120) or residual.shape != (rows, 4, 5120):
        return False
    if output.shape != (hidden.shape if reduce else residual.shape):
        return False
    if post.shape != (rows, 4, 1) or combination.shape != (rows, 4, 4):
        return False
    if pre is not None and pre.shape != (rows, 4):
        return False
    mode = "post" if not reduce else ("mean" if pre is None else "weighted")
    post = post.view(rows, 4)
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
    _run_compiled(
        build_post(mode, hidden.device.index),
        output,
        *operands,
        rows,
        current_stream_arg(hidden.device),
    )
    return True
