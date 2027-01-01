# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The checks and the launch that the hosts of the gfx1250 top-k kernels share."""

from __future__ import annotations

import torch

from aiter.jit.utils.chip_info import get_gfx_runtime

from .comm_collectives_host_shared import launch_preloaded
from .kernels.tensor_shim import current_stream_arg


def on_current_gpu(*tensors: torch.Tensor) -> bool:
    """Whether all *tensors* are on the current device and it is a gfx1250."""
    device = tensors[0].device
    if device.type != "cuda" or device.index != torch.cuda.current_device():
        return False
    for t in tensors[1:]:
        if t.device != device:
            return False
    return get_gfx_runtime() == "gfx1250"


# A launch needs most of what the checks ask a tensor for, and asking costs time on every
# call, so the next two return it.


def matrix(
    t: torch.Tensor, dtype: torch.dtype, cols: int | None = None, align: int = 16
) -> tuple[int, int, int, int] | None:
    """(address, rows, columns, items from one row to the next) if *t* is a matrix with
    at least *cols* (None: any number of) columns, the items of a row are neighbours in
    memory and every row starts at a multiple of *align* bytes. Else None."""
    if t.dtype != dtype or t.dim() != 2 or t.is_neg():
        return None
    rows, width = t.shape
    row, step = t.stride()
    begin = t.data_ptr()
    if cols is None:
        cols = width
    if step != 1 or row < cols or width < cols:
        return None
    if (begin | row * dtype.itemsize) % align:
        return None
    return begin, rows, width, row


def vector(t: torch.Tensor, dtype: torch.dtype) -> tuple[int, int] | None:
    """(address, items) if *t* is a vector of neighbours in memory. Else None."""
    if t.dtype != dtype or t.dim() != 1 or t.is_neg() or not t.is_contiguous():
        return None
    begin = t.data_ptr()
    return None if begin % dtype.itemsize else (begin, t.shape[0])


def span(begin: int, rows: int, row: int, cols: int, itemsize: int) -> tuple[int, int]:
    """The addresses of the first byte of *rows* rows of *cols* items, *row* items apart,
    and of the first byte behind them."""
    return begin, begin + ((rows - 1) * row + cols) * itemsize


def storage_range(t: torch.Tensor) -> tuple[int, int]:
    """The addresses of the first byte of the storage of *t* and of the first byte
    behind it."""
    storage = t.untyped_storage()
    begin = storage.data_ptr()
    return begin, begin + storage.nbytes()


def overlap(a: tuple[int, int], *others: tuple[int, int]) -> bool:
    """Whether the range of addresses *a* has a byte in common with one of *others*."""
    begin, end = a
    for first, last in others:
        if begin < last and first < end:
            return True
    return False


def launch_kernel(launcher, device: torch.device, *args) -> None:
    """Launch on the current stream of *device*, never as the first launch inside a graph
    capture: the compiler cannot run there."""
    launch_preloaded(launcher, *args, current_stream_arg(device), owner="top-k")
