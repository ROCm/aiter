# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch for the gfx1250 kernel that finds which top-2,048 candidates of one DCP rank
are among the 2,048 best of all ranks."""

from __future__ import annotations

import functools

import torch

from .comm_collectives_host_shared import preload_launcher
from .kernels.tensor_shim import current_stream_arg
from .kernels.topk.dcp_own_select_gfx1250 import (
    RANKS,
    TOPK,
    make_dcp_own_select_kernel,
)
from .topk_host_gfx1250 import launch_kernel, matrix, on_current_gpu, overlap, span

# Half width of the window in sampled keys of 1,024. Wider: more keys take the slow way
# through the band. Narrower: more rows miss their window and are read again.
MARGIN = 60


@functools.cache
def _launcher(ranks: int, device: int):
    return make_dcp_own_select_kernel(ranks=ranks)


def _call(keys: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, rank: int):
    """(device, ranks, the arguments of the launch), None if the kernel cannot do this
    call."""
    if keys.dtype != torch.int32 or keys.dim() != 3 or keys.is_neg():
        return None
    ranks, rows, width = keys.shape
    if ranks not in RANKS or not rows or width != TOPK or not 0 <= rank < ranks:
        return None
    # Rows of all ranks, every one at a multiple of 16 bytes.
    begin, (plane, row, step) = keys.data_ptr(), keys.stride()
    if step != 1 or row < TOPK or plane < (rows - 1) * row + TOPK:
        return None
    if (begin | 4 * row | 4 * plane) % 16:
        return None
    own, marks = matrix(ids, torch.int32, TOPK), matrix(out, torch.int32, TOPK)
    if own is None or marks is None:
        return None
    if own[1:3] != (rows, TOPK) or marks[1:3] != (rows, TOPK):
        return None
    read = begin, begin + 4 * ((ranks - 1) * plane + (rows - 1) * row + TOPK)
    used = span(own[0], rows, own[3], TOPK, 4)
    if overlap(span(marks[0], rows, marks[3], TOPK, 4), read, used):
        return None
    if not on_current_gpu(keys, ids, out):
        return None
    strides = plane * 4, row * 4, own[3] * 4, marks[3] * 4
    args = begin, own[0], marks[0], *strides, rank, MARGIN, rows
    return keys.device, ranks, args


def takes_dcp_own_select(
    keys: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, rank: int
) -> bool:
    """Whether :func:`dcp_own_select` can do this call."""
    return _call(keys, ids, out, rank) is not None


def try_dcp_own_select(
    keys: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, rank: int
) -> bool:
    """:func:`dcp_own_select`, or False and no launch if it cannot do this call."""
    call = _call(keys, ids, out, rank)
    if call is None:
        return False
    device, ranks, args = call
    launch_kernel(_launcher(ranks, device.index), device, *args)
    return True


def dcp_own_select(
    keys: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, rank: int
) -> torch.Tensor:
    """The ids of the candidates of *rank* that are among the 2,048 best of every row
    into *out*, each at its place, -1 for the others.

    keys: int32 [ranks, rows, 2048], the keys of the scores of 4 or 8 ranks, INT32_MIN:
    empty. ids: int32 [rows, 2048], ~id of the candidates of *rank*. Both as
    ``topk_prefill_pack`` writes them with ``planar=True``. Equal keys at the end of the
    2,048 go to the lower rank first, then to the lower place, so the results of all
    ranks fit together.
    """
    if not try_dcp_own_select(keys, ids, out, rank):
        raise ValueError(
            f"dcp_own_select cannot take rank {rank} of {tuple(keys.shape)} "
            f"{keys.dtype} into {tuple(out.shape)} {out.dtype}"
        )
    return out


def preload_dcp_own_select(ranks=RANKS) -> None:
    """Compile and load the kernels for these numbers of ranks on the current device, so
    that a graph capture can launch them."""
    args = [0] * 8 + [MARGIN, 1, current_stream_arg()]
    for n in ranks:
        preload_launcher(_launcher(n, torch.cuda.current_device()), *args)
