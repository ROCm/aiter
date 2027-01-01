# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch for the gfx1250 top-2,048 of every row of the DSA prefill scores."""

from __future__ import annotations

import functools

import torch

from .comm_collectives_host_shared import preload_launcher
from .kernels.tensor_shim import current_stream_arg
from .kernels.topk.topk_prefill_gfx1250 import (
    OUTPUTS,
    TOPK,
    make_topk_prefill_kernel,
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

MAX_ROWS = (1 << 24) - 1
# Scores per row with an exact test.
MAX_WIDTH = 1048576
MAX_WIDTH_PACK = 524288
MAX_WORLD = 64
# Few rows wider than this are faster with the radix top-k, which spreads a row over
# the GPU.
RADIX_ROWS, RADIX_WIDTH = 16, 524288
# A row gets 8 waves up to FEW_ROWS rows, two for each compute unit, and up to LONG_ROWS
# rows of at least LONG scores. Otherwise 4: twice as many rows are at work then.
FEW_ROWS, LONG_ROWS, LONG = 512, 2048, 98304
# About margin * 2,048 scores of a row pass the first threshold.
MARGIN, MARGIN_LONG, MARGIN_WIDTH = 1.41, 1.65, 200000


@functools.cache
def _launcher(waves: int, output: str, device: int):
    return make_topk_prefill_kernel(waves=waves, output=output)


def _waves(rows: int, width: int) -> int:
    return 8 if rows <= (LONG_ROWS if width >= LONG else FEW_ROWS) else 4


def _scores(logits, row_starts, row_ends, max_width: int, *others):
    """What a launch needs of these tensors, all on one device with *others*: (device,
    rows, columns, items from one row to the next, addresses of the three). None if the
    kernel cannot read them."""
    # The kernel takes a row from any score on.
    scores = matrix(logits, torch.float32, align=4)
    if scores is None:
        return None
    begin, rows, width, stride = scores
    if not (0 < rows <= MAX_ROWS and 0 < width <= max_width):
        return None
    starts, ends = vector(row_starts, torch.int32), vector(row_ends, torch.int32)
    if starts is None or ends is None or starts[1] != rows or ends[1] != rows:
        return None
    # It reads from the 128-byte line of the row start to the 16 bytes that hold the last
    # score.
    _, end = span(begin, rows, stride, width, 4)
    first, last = storage_range(logits)
    if begin & ~127 < first or (end + 15) & ~15 > last:
        return None
    if not on_current_gpu(logits, row_starts, row_ends, *others):
        return None
    return logits.device, rows, width, stride, begin, starts[0], ends[0]


def _ids_call(logits, row_starts, row_ends, indices, k: int):
    """(:func:`_scores`, address of the ids, bytes from one row of them to the next).
    None if the kernel cannot do this call."""
    if k != TOPK:
        return None
    ids = matrix(indices, torch.int32, TOPK, align=4)
    if ids is None:
        return None
    scores = _scores(logits, row_starts, row_ends, MAX_WIDTH, indices)
    if scores is None or ids[1] != scores[1]:
        return None
    begin, rows, _, stride = ids
    # Loads and stores of a row overlap in time.
    if overlap(
        span(begin, rows, stride, TOPK, 4),
        storage_range(logits),
        storage_range(row_starts),
        storage_range(row_ends),
    ):
        return None
    return scores, begin, 4 * stride


def _records_call(
    logits, row_starts, row_ends, k: int, rank: int, world_size: int, interleave: int
):
    """:func:`_scores`, None if the kernel cannot do this call."""
    if k != TOPK or interleave != 1 or row_starts is None:
        return None
    if not (0 <= rank < world_size and 1 < world_size <= MAX_WORLD):
        return None
    return _scores(logits, row_starts, row_ends, MAX_WIDTH_PACK)


def takes_topk_prefill(logits, row_starts, row_ends, indices, k: int = TOPK) -> bool:
    """Whether :func:`topk_prefill` can do this call, and faster than the radix top-k."""
    call = _ids_call(logits, row_starts, row_ends, indices, k)
    if call is None:
        return False
    _, rows, width, *_ = call[0]
    return rows >= RADIX_ROWS or width <= RADIX_WIDTH


def takes_topk_prefill_pack(
    logits,
    row_starts,
    row_ends,
    k: int = TOPK,
    rank: int = 0,
    world_size: int = 1,
    interleave: int = 1,
) -> bool:
    """Whether :func:`topk_prefill_pack` can do this call."""
    call = _records_call(logits, row_starts, row_ends, k, rank, world_size, interleave)
    return call is not None


def _launch(scores, out: int, out_stride: int, output: str, rank=0, world=1):
    device, rows, width, stride, *addresses = scores
    launch_kernel(
        _launcher(_waves(rows, width), output, device.index),
        device,
        *addresses,
        out,
        stride,
        out_stride,
        rows,
        MARGIN_LONG if width > MARGIN_WIDTH else MARGIN,
        rank,
        world,
    )


def try_topk_prefill(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    indices: torch.Tensor,
) -> bool:
    """:func:`topk_prefill`, or False and no launch if it cannot do this call."""
    call = _ids_call(logits, row_starts, row_ends, indices, TOPK)
    if call is None:
        return False
    _launch(*call, "indices")
    return True


def topk_prefill(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Positions of the 2,048 largest of ``logits[r, row_starts[r]:row_ends[r]]`` into
    ``indices[r, :2048]``, relative to the row start and in any order.

    Any choice among equal scores, -0 == +0, NaN lowest, -1 behind a row of fewer than
    2,048 scores. Callers must supply 0 <= start <= end <= width.
    """
    if not try_topk_prefill(logits, row_starts, row_ends, indices):
        raise ValueError("topk_prefill cannot take these tensors")
    return indices


def try_topk_prefill_pack(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    k: int,
    rank: int,
    world_size: int,
    interleave: int = 1,
    planar: bool = False,
) -> torch.Tensor | None:
    """:func:`topk_prefill_pack`, or None and no launch if it cannot do this call."""
    call = _records_call(logits, row_starts, row_ends, k, rank, world_size, interleave)
    if call is None:
        return None
    device, rows, *_ = call
    if planar:
        out = torch.empty((2, rows, TOPK), dtype=torch.int32, device=device)
        _launch(call, out.data_ptr(), 4 * TOPK, "planar", rank, world_size)
    else:
        out = torch.empty((rows, TOPK), dtype=torch.int64, device=device)
        _launch(call, out.data_ptr(), 8 * TOPK, "packed", rank, world_size)
    return out


def topk_prefill_pack(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    rank: int,
    world_size: int,
    planar: bool = False,
) -> torch.Tensor:
    """The same top-k as records for the merge of the DCP ranks, int64 [rows, 2048].

    High word: the score in signed order, low word: ``~(position * world_size + rank)``,
    INT64_MIN for an empty slot, a NaN or an infinity. *planar*: int32 [2, rows, 2048],
    first the high words, then the low words.
    """
    out = try_topk_prefill_pack(
        logits, row_starts, row_ends, TOPK, rank, world_size, planar=planar
    )
    if out is None:
        raise ValueError("topk_prefill_pack cannot take this call")
    return out


def preload_topk_prefill(outputs=OUTPUTS) -> None:
    """Compile and load the kernels for *outputs* on the current device, so that a graph
    capture can launch them."""
    args = [0] * 6 + [1, MARGIN, 0, 1]
    for output in outputs:
        for waves in (4, 8):
            launcher = _launcher(waves, output, torch.cuda.current_device())
            preload_launcher(launcher, *args, current_stream_arg())
