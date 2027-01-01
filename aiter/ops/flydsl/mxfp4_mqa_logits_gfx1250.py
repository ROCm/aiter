# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Host launch for the gfx1250 MQA logits of a prefill over contiguous MXFP4 keys."""

from __future__ import annotations

import functools
import math
from typing import NamedTuple

import torch

from aiter.jit.utils.chip_info import get_cu_num, get_gfx_runtime
from aiter.ops.triton.attention import mqa_logits_mxfp4 as triton_op

from .comm_collectives_host_shared import launch_preloaded, preload_launcher
from .kernels.mqa_logits.mxfp4_mqa_logits_gfx1250 import (
    BLOCK_ROWS,
    HEADS,
    TABLE_BLOCKS,
    TILE_KEYS,
    make_mxfp4_mqa_logits_kernel,
)
from .kernels.tensor_shim import current_stream_arg

MIN_ROWS = 32  # with fewer rows the Triton kernel adds in FP32: other bits


@functools.cache
def _launcher(device: int):
    launch = make_mxfp4_mqa_logits_kernel()
    # 8 addresses, 3 strides, 9 numbers, the grid.
    preload_launcher(launch, *[0] * 8, *[1] * 10, 1, current_stream_arg())
    return launch


def preload_mxfp4_mqa_logits() -> None:
    """Compile and load the kernel on the current device, else the first call does it."""
    _launcher(torch.cuda.current_device())


def _fits(q, q_scale, kv, kv_scale, weights, starts, ends, out) -> bool:
    """Types, layouts, sizes and alignment that the kernel needs. *out* None: a new
    tensor, which fits."""
    if q.dim() != 3 or kv.dim() != 2 or get_gfx_runtime() != "gfx1250":
        return False
    rows, keys = q.shape[0], kv.shape[0]
    # Above, groups * blocks and the offsets of the keys do not fit in 32 bits.
    if not (MIN_ROWS <= rows < 1 << 18 and 0 < keys < 1 << 28):
        return False
    device = torch.cuda.current_device()
    u8, i32, f32 = torch.uint8, torch.int32, torch.float32
    # (tensor, shape, type, alignment of its address)
    given = [
        (q, (rows, HEADS, 64), u8, 16),
        (q_scale, (rows, HEADS, 4), u8, 4),
        (kv, (keys, 64), u8, 16),
        (kv_scale, (keys, 4), u8, 16),
        (weights, (rows, HEADS), f32, 4),
        (starts, (rows,), i32, 4),
        (ends, (rows,), i32, 4),
    ]
    if out is not None:
        given.insert(0, (out, (rows, keys), f32, 16))
    for t, shape, dtype, align in given:
        if t.shape != shape or t.dtype != dtype or t.layout != torch.strided:
            return False
        if not t.is_cuda or t.get_device() != device or t.data_ptr() % align:
            return False
        if t.is_neg() or (
            out is not None and t is not out and torch._C._overlaps(t, out)
        ):
            return False
    if out is not None:
        step = out.stride(0)
        if out.stride(1) != 1 or step % 4 or not keys <= step < 1 << 28:
            return False
    if not all(t.is_contiguous() for t in (q_scale, kv, kv_scale, starts, ends)):
        return False
    # Tiles have rows of 4 keys: up to 3 keys behind the last one are read.
    end = kv.storage_offset() + (keys + -keys % 4) * 64
    return (
        q.stride()[1:] == (64, 1)
        and weights.stride(1) == 1
        and HEADS * 64 <= q.stride(0) < 1 << 31
        and q.stride(0) % 16 == 0
        and HEADS <= weights.stride(0) < 1 << 29
        and end <= kv.untyped_storage().nbytes()
    )


class Plan(NamedTuple):
    """How the blocks of rows are cut into workgroups."""

    groups: int  # for equal shares
    launch: int
    size: int
    splits: int


def _equal_shares(blocks: int, tiles: int, places: int) -> int:
    work = blocks * tiles
    rounds = max(1, -(-blocks // places), min(64, round(work / places / 20)))
    return min(work, rounds * places)


def _mixed(blocks: int, tiles: int, places: int, groups: int) -> Plan:
    """What the kernel does if it finds rows of several prompts, which only the GPU knows.
    Speed only."""
    if blocks <= min(places // 2, TABLE_BLOCKS):
        # Every group looks at all windows: too slow for more blocks.
        groups = min(groups, 2 * places)
        few, spare = groups // blocks, groups - blocks
        by_work = tiles > 3 * few and 4 * spare >= blocks
        return Plan(groups, groups, -1 if by_work else 0, places)
    # A piece grows with the square root of the work. launch * blocks stays below 2^32.
    size = min(tiles, max(1, round(math.sqrt(blocks * tiles / 360))))
    size = max(size, -(-tiles // max(1, (2**32 - 1) // blocks**2)))
    splits = -(-tiles // size)
    return Plan(groups, max(groups, blocks * splits), size, splits)


def plan_mxfp4_mqa_logits(
    q,
    q_scale,
    kv,
    kv_scale,
    weights,
    cu_starts,
    cu_ends,
    clean_logits=True,
    out=None,
    max_window=None,
    prompts=None,
) -> Plan | None:
    """How the kernel does this call of :func:`mxfp4_mqa_logits`, None if it cannot."""
    tensors = q, q_scale, kv, kv_scale, weights, cu_starts, cu_ends, out
    if clean_logits or not _fits(*tensors):
        return None
    rows, keys = q.shape[0], kv.shape[0]
    blocks = -(-rows // BLOCK_ROWS)
    window = keys if max_window is None else max(1, min(keys, max_window + BLOCK_ROWS))
    tiles = -(-window // TILE_KEYS)
    places = 32 // BLOCK_ROWS * get_cu_num()  # room for 16 waves per compute unit
    groups = _equal_shares(blocks, tiles, places)
    if prompts == 1:
        return Plan(groups, groups, 0, 1)
    return _mixed(blocks, tiles, places, groups)


def mxfp4_mqa_logits(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    kv: torch.Tensor,
    kv_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_starts: torch.Tensor,
    cu_ends: torch.Tensor,
    clean_logits: bool = True,
    out: torch.Tensor | None = None,
    max_window: int | None = None,
    prompts: int | None = None,
    *,
    plan: Plan | None = None,
) -> torch.Tensor:
    """The call and the bits of ``mxfp4_mqa_logits`` in
    aiter.ops.triton.attention.mqa_logits_mxfp4, which still does the calls that do not
    fit here. *prompts*: how many prompts the rows belong to, if known. Speed only."""
    heads = q, q_scale, kv, kv_scale, weights, cu_starts, cu_ends
    if plan is None:
        plan = plan_mxfp4_mqa_logits(*heads, clean_logits, out, max_window, prompts)
    if plan is None:
        return triton_op.mxfp4_mqa_logits(*heads, clean_logits, out, max_window)
    rows, keys = q.shape[0], kv.shape[0]
    if out is None:
        out = torch.empty(
            rows, -(-keys // 256) * 256, device=q.device, dtype=torch.float32
        )
        out = out[:, :keys]
    blocks = -(-rows // BLOCK_ROWS)
    launch_preloaded(
        _launcher(q.get_device()),
        *(t.data_ptr() for t in (*heads, out)),
        q.stride(0),
        weights.stride(0) * 4,
        out.stride(0),
        rows,
        keys,
        plan.splits,
        plan.groups // blocks,
        plan.groups % blocks,
        (1 << 32) // blocks + 1,
        plan.size,
        plan.launch,
        current_stream_arg(q.device),
        owner="mxfp4_mqa_logits",
    )
    return out
