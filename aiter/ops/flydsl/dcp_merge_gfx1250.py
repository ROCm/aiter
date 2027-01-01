# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch for the gfx1250 merge of the top-2,048 candidates of all DCP ranks."""

from __future__ import annotations

import functools

import torch

from .comm_collectives_host_shared import preload_launcher
from .kernels.tensor_shim import current_stream_arg
from .kernels.topk.dcp_merge_gfx1250 import RANKS, TOPK, make_dcp_merge_kernel
from .topk_host_gfx1250 import launch_kernel, matrix, on_current_gpu, overlap, span

# Half width of the window in sampled records of 1,024. Wider: more records take the slow
# way through the band. Narrower: more rows miss their window and are read again.
MARGIN = 70


@functools.cache
def _launcher(ranks: int, device: int):
    return make_dcp_merge_kernel(ranks=ranks)


def _call(records: torch.Tensor, ids: torch.Tensor):
    """(device, ranks, the arguments of the launch), None if the kernel cannot do this
    call."""
    given, wanted = matrix(records, torch.int64), matrix(ids, torch.int32, TOPK)
    if given is None or wanted is None:
        return None
    begin, rows, width, stride = given
    out, out_rows, cols, out_stride = wanted
    ranks, rest = divmod(width, TOPK)
    if not rows or rest or ranks not in RANKS or out_rows != rows or cols != TOPK:
        return None
    read = span(begin, rows, stride, width, 8)
    if overlap(read, span(out, rows, out_stride, TOPK, 4)):
        return None
    if not on_current_gpu(records, ids):
        return None
    return records.device, ranks, (begin, out, stride * 8, out_stride * 4, MARGIN, rows)


def takes_dcp_merge(records: torch.Tensor, ids: torch.Tensor) -> bool:
    """Whether :func:`dcp_merge` can do this call."""
    return _call(records, ids) is not None


def try_dcp_merge(records: torch.Tensor, ids: torch.Tensor) -> bool:
    """:func:`dcp_merge`, or False and no launch if it cannot do this call."""
    call = _call(records, ids)
    if call is None:
        return False
    device, ranks, args = call
    launch_kernel(_launcher(ranks, device.index), device, *args)
    return True


def dcp_merge(records: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """The ids of the 2,048 largest of every row of *records* into *ids*, in any order.

    records: int64 [rows, ranks * 2048], the lists of 4 or 8 ranks from
    ``topk_prefill_pack``. High word: the score's key, low word: ~id, INT64_MIN: empty.
    A row of fewer records gets -1 for the missing ids.
    """
    if not try_dcp_merge(records, ids):
        raise ValueError(
            f"dcp_merge cannot take {tuple(records.shape)} {records.dtype} into "
            f"{tuple(ids.shape)} {ids.dtype}"
        )
    return ids


def preload_dcp_merge(ranks=RANKS) -> None:
    """Compile and load the kernels for these numbers of ranks on the current device, so
    that a graph capture can launch them."""
    args = [0] * 4 + [MARGIN, 1, current_stream_arg()]
    for n in ranks:
        preload_launcher(_launcher(n, torch.cuda.current_device()), *args)
