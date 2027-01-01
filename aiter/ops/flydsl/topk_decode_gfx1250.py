# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch for the gfx1250 stable top-2,048 of every row of the DSA decode scores."""

from __future__ import annotations

import functools

import torch

from .comm_collectives_host_shared import preload_launcher
from .kernels.tensor_shim import current_stream_arg
from .kernels.topk.topk_decode_gfx1250 import (
    MAX_PAGES,
    PAGE_BITS,
    TOPK,
    make_topk_decode_kernel,
)
from .topk_host_gfx1250 import (
    launch_kernel,
    matrix,
    on_current_gpu,
    overlap,
    span,
    storage_range,
    vector,
)

# Rows with an exact test. The work-groups share nothing, so the kernel has no limit.
MAX_ROWS = 1024
# One bit per score has to fit into LDS, and one more behind the row.
MAX_WIDTH = (MAX_PAGES << PAGE_BITS) - 1
MAX_NEXT_N = 4096
# Safety of the first threshold in standard deviations of the sample count: short rows,
# and rows whose sample is only a part of them. They change the time, not the result.
MARGIN_SHORT, MARGIN_LONG = 3.5, 6.0


@functools.cache
def _launcher(pages: int, device: int):
    return make_topk_decode_kernel(pages=pages)


def _pages(width: int) -> int:
    """Pages of the bitmap over a row of *width* scores, a power of two."""
    return 1 << (width >> PAGE_BITS).bit_length()


def _rows(t: torch.Tensor, dtype, cols: int | None = None, rows: int | None = None):
    """(first and end address, items from one row to the next, rows, columns) of the
    first *rows* rows of *cols* items (None: all) if the kernel can use them, 16 bytes at
    a time. Else None."""
    found = matrix(t, dtype, cols)
    if found is None:
        return None
    begin, have, width, stride = found
    rows, cols = have if rows is None else rows, width if cols is None else cols
    if have < rows or stride >= 1 << 30:
        return None
    used = span(begin, rows, stride, cols, 4)
    if used[1] + 4 * (-cols % 4) > storage_range(t)[1]:
        return None
    return used, stride, rows, cols


def _call(logits, next_n, seq_lens, indices, k: int, values):
    """(device, width, the arguments of the launch), None if the kernel cannot do this
    call."""
    if k != TOPK or indices is None:
        return None
    if not isinstance(next_n, int) or not 1 <= next_n <= MAX_NEXT_N:
        return None
    scores = _rows(logits, torch.float32)
    if scores is None:
        return None
    read, stride, rows, width = scores
    if not (0 < rows <= MAX_ROWS and 0 < width <= MAX_WIDTH):
        return None
    lengths, needed = vector(seq_lens, torch.int32), -(-rows // next_n)
    if lengths is None or lengths[1] < needed:
        return None
    ids = _rows(indices, torch.int32, TOPK, rows)
    if ids is None:
        return None
    # Rows are written while others are read.
    used = [read, span(lengths[0], needed, 1, 1, 4)]
    if overlap(ids[0], *used):
        return None
    tensors, best, best_stride = (logits, seq_lens, indices), 0, 0
    if values is not None:
        found = _rows(values, torch.float32, TOPK, rows)
        if found is None or overlap(found[0], ids[0], *used):
            return None
        tensors, best, best_stride = (*tensors, values), found[0][0], found[1]
    if not on_current_gpu(*tensors):
        return None
    pointers = read[0], lengths[0], ids[0][0], best
    strides = stride, ids[1], best_stride
    margins = MARGIN_SHORT, MARGIN_LONG
    return logits.device, width, (*pointers, *strides, width, next_n, *margins, rows)


def takes_topk_decode(
    logits, next_n, seq_lens, indices, k: int = TOPK, values=None
) -> bool:
    """Whether :func:`topk_decode` can do this call."""
    return _call(logits, next_n, seq_lens, indices, k, values) is not None


def try_topk_decode(
    logits: torch.Tensor,
    next_n: int,
    seq_lens: torch.Tensor,
    indices: torch.Tensor,
    k: int = TOPK,
    values: torch.Tensor | None = None,
) -> bool:
    """:func:`topk_decode`, or False and no launch if it cannot do this call."""
    call = _call(logits, next_n, seq_lens, indices, k, values)
    if call is None:
        return False
    device, width, args = call
    launch_kernel(_launcher(_pages(width), device.index), device, *args)
    return True


def topk_decode(
    logits: torch.Tensor,
    next_n: int,
    seq_lens: torch.Tensor,
    indices: torch.Tensor,
    values: torch.Tensor | None = None,
) -> torch.Tensor:
    """Positions of the 2,048 largest of the first L scores of every row into
    ``indices[r, :2048]``, ascending, and the scores themselves into *values*.

    ``L = clamp(seq_lens[r // next_n] - next_n + r % next_n + 1, 0, width)``. NaN is
    largest, -0 < +0, and of equal scores the lower position wins. Behind the L scores of
    a shorter row stand -1 and -inf.
    """
    if logits.shape[0] and not try_topk_decode(
        logits, next_n, seq_lens, indices, TOPK, values
    ):
        raise ValueError("topk_decode cannot take this call")
    return indices


def preload_topk_decode() -> None:
    """Compile and load the kernels for all widths on the current device, so that a graph
    capture can launch them."""
    args = [0] * 4 + [4] * 3 + [1] * 2 + [0.0] * 2
    pages = 1
    while pages <= MAX_PAGES:
        launcher = _launcher(pages, torch.cuda.current_device())
        preload_launcher(launcher, *args, 1, current_stream_arg())
        pages *= 2
